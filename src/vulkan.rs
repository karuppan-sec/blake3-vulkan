//! Small Vulkan compute layer. Host buffers are ordinary page-aligned memory
//! imported into Vulkan, so an integrated GPU reads them with no copy at all.
use ash::{Device, Entry, Instance, ext, vk};
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::cell::{Cell, RefCell};
use std::ffi::CStr;

pub type R<T> = Result<T, String>;
pub const CHUNK: usize = 1024;
const HOST_CVS: usize = 512; // the GPU reduces each batch to this many values
const GROUP: u32 = 64;
const PAGE: usize = 65536;

fn vkerr<T>(what: &str, r: Result<T, vk::Result>) -> R<T> {
    r.map_err(|e| format!("{what} failed: {e:?}"))
}

pub struct Vulkan {
    entry: Entry,
    instance: Instance,
}

impl Vulkan {
    pub fn new() -> R<Vulkan> {
        unsafe {
            let entry = Entry::load().map_err(|e| format!("cannot load Vulkan; is a GPU driver installed? ({e})"))?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
            let info = vk::InstanceCreateInfo::default().application_info(&app);
            let instance = vkerr("vkCreateInstance", entry.create_instance(&info, None))?;
            Ok(Vulkan { entry, instance })
        }
    }

    /// Real GPUs, each listed once, integrated first. `software` adds CPU
    /// renderers and is meant for testing only.
    pub fn gpus(&self, software: bool) -> R<Vec<vk::PhysicalDevice>> {
        let all = vkerr("listing GPUs", unsafe { self.instance.enumerate_physical_devices() })?;
        let mut out: Vec<(vk::PhysicalDevice, vk::PhysicalDeviceProperties)> = vec![];
        for d in all {
            let p = unsafe { self.instance.get_physical_device_properties(d) };
            let real = matches!(p.device_type, vk::PhysicalDeviceType::INTEGRATED_GPU | vk::PhysicalDeviceType::DISCRETE_GPU);
            let name = p.device_name_as_c_str().unwrap_or(c"?").to_string_lossy().into_owned();
            // Skip the Direct3D 12 translation layer and repeated entries.
            let duplicate = out.iter().any(|(_, q)| (q.vendor_id, q.device_id) == (p.vendor_id, p.device_id));
            if (real || software) && !name.contains("Direct3D12") && !duplicate && p.api_version >= vk::API_VERSION_1_1 {
                out.push((d, p));
            }
        }
        out.sort_by_key(|(_, p)| p.device_type != vk::PhysicalDeviceType::INTEGRATED_GPU);
        Ok(out.into_iter().map(|x| x.0).collect())
    }

    pub fn open(&self, pd: vk::PhysicalDevice) -> R<Gpu> {
        unsafe {
            let i = &self.instance;
            let p = i.get_physical_device_properties(pd);
            let name = p.device_name_as_c_str().unwrap_or(c"?").to_string_lossy().into_owned();
            let have = vkerr("listing extensions", i.enumerate_device_extension_properties(pd))?;
            let has = |n: &CStr| have.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
            if !has(ext::external_memory_host::NAME) {
                return Err(format!("{name}: the driver cannot share RAM directly (VK_EXT_external_memory_host)"));
            }
            // A compute-only queue keeps the work away from the desktop's queue.
            let fams = i.get_physical_device_queue_family_properties(pd);
            let usable = |f: &vk::QueueFamilyProperties| f.queue_flags.contains(vk::QueueFlags::COMPUTE) && f.timestamp_valid_bits > 0;
            let family = fams
                .iter()
                .position(|f| usable(f) && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .or_else(|| fams.iter().position(usable))
                .ok_or(format!("{name}: no usable compute queue"))?;
            let ts_mask = match fams[family].timestamp_valid_bits {
                64.. => u64::MAX,
                n => (1 << n) - 1,
            };
            let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family as u32).queue_priorities(&[1.0])];
            let mut exts = vec![ext::external_memory_host::NAME.as_ptr()];
            // Optional: lets `tune` choose how many threads run in lockstep.
            let (mut lo, mut hi) = (0, 0);
            if has(ext::subgroup_size_control::NAME) {
                let mut sp = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
                i.get_physical_device_properties2(pd, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut sp));
                let mut sf = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
                i.get_physical_device_features2(pd, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut sf));
                if sf.subgroup_size_control != 0 && sp.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE) {
                    (lo, hi) = (sp.min_subgroup_size, sp.max_subgroup_size);
                    exts.push(ext::subgroup_size_control::NAME.as_ptr());
                }
            }
            let mut on = vk::PhysicalDeviceSubgroupSizeControlFeatures::default().subgroup_size_control(true);
            let mut info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&exts);
            if hi > 0 {
                info = info.push_next(&mut on);
            }
            let dev = vkerr("vkCreateDevice", i.create_device(pd, &info, None))?;
            let import = ext::external_memory_host::Device::new(i, &dev);
            let queue = dev.get_device_queue(family as u32, 0);

            let bind = |b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            };
            let binds = [bind(0), bind(1)];
            let set_layout = vkerr("descriptor layout", dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None))?;
            let (sets, push) = ([set_layout], [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(20)]);
            let layout = vkerr("pipeline layout", dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&push), None))?;
            let mut g = Gpu {
                integrated: p.device_type != vk::PhysicalDeviceType::DISCRETE_GPU,
                mem: i.get_physical_device_memory_properties(pd),
                tick: p.limits.timestamp_period as f64 / 1e9,
                name, dev, import, queue, family: family as u32, ts_mask, set_layout, layout,
                subgroups: (lo, hi), chunks: Cell::default(), group: Cell::new(GROUP), parents: vk::Pipeline::null(), pipelines: RefCell::default(),
            };
            // Fastest setups measured with `tune` and `reads`. Where the driver
            // offers a choice (AMD): 32 threads in lockstep, 128-byte reads, and a
            // cap on running threads so that they do not flood the cache. With a
            // fixed size (NVIDIA): 32 threads load memory as a team.
            let (spv, size): (&[u8], _) = if lo <= 32 && hi > 32 {
                (include_bytes!("reads/r2_16.spv"), Some(32))
            } else {
                (include_bytes!("reads/s2.spv"), None)
            };
            g.group.set(32);
            g.parents = g.pipeline(include_bytes!("parents.spv"), size)?;
            g.chunks.set(g.pipeline(spv, size)?);
            Ok(g)
        }
    }
}
impl Drop for Vulkan {
    fn drop(&mut self) {
        unsafe { self.instance.destroy_instance(None) };
        let _ = &self.entry; // must outlive the instance
    }
}

pub struct Gpu {
    pub name: String,
    pub integrated: bool,
    dev: Device,
    import: ext::external_memory_host::Device,
    mem: vk::PhysicalDeviceMemoryProperties,
    queue: vk::Queue,
    family: u32,
    tick: f64,
    ts_mask: u64,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    /// Smallest and largest selectable subgroup size, or zeros.
    pub subgroups: (u32, u32),
    /// The chunk shader in use; `tune` swaps it.
    pub chunks: Cell<vk::Pipeline>,
    /// Threads per workgroup in that shader.
    pub group: Cell<u32>,
    parents: vk::Pipeline,
    pipelines: RefCell<Vec<vk::Pipeline>>, // everything to destroy
}
impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let d = &self.dev;
            let _ = d.device_wait_idle();
            for p in self.pipelines.borrow().iter() {
                d.destroy_pipeline(*p, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_device(None);
        }
    }
}

/// Plain page-aligned memory; no GPU involved yet.
pub struct Ram {
    pub ptr: *mut u8,
    pub len: usize,
}
impl Ram {
    pub fn new(len: usize) -> Ram {
        let len = len.next_multiple_of(PAGE);
        let l = Layout::from_size_align(len, PAGE).unwrap();
        let ptr = unsafe { alloc_zeroed(l) };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(l);
        }
        Ram { ptr, len }
    }
    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}
impl Drop for Ram {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, Layout::from_size_align(self.len, PAGE).unwrap()) };
    }
}

pub struct Buf<'g> {
    gpu: &'g Gpu,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
}
impl Drop for Buf<'_> {
    fn drop(&mut self) {
        unsafe {
            self.gpu.dev.destroy_buffer(self.buf, None);
            self.gpu.dev.free_memory(self.mem, None);
        }
    }
}

const BUF_USE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw() | vk::BufferUsageFlags::TRANSFER_SRC.as_raw() | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);

impl Gpu {
    /// Compile a shader, optionally for a fixed subgroup size.
    pub fn pipeline(&self, spv: &[u8], subgroup: Option<u32>) -> R<vk::Pipeline> {
        let words = ash::util::read_spv(&mut std::io::Cursor::new(spv)).map_err(|e| e.to_string())?;
        unsafe {
            let module = vkerr("shader module", self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None))?;
            let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(subgroup.unwrap_or(0));
            let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            if subgroup.is_some() {
                stage = stage.push_next(&mut size);
            }
            let infos = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.layout)];
            let r = self.dev.create_compute_pipelines(vk::PipelineCache::null(), &infos, None).map_err(|e| e.1);
            self.dev.destroy_shader_module(module, None);
            let p = vkerr("compiling the shader", r)?[0];
            self.pipelines.borrow_mut().push(p);
            Ok(p)
        }
    }

    fn memory_type(&self, bits: u32, want: &[vk::MemoryPropertyFlags]) -> R<u32> {
        for w in want {
            for i in 0..self.mem.memory_type_count {
                if bits & (1 << i) != 0 && self.mem.memory_types[i as usize].property_flags.contains(*w) {
                    return Ok(i);
                }
            }
        }
        Err(format!("{}: no suitable memory type", self.name))
    }

    /// GPU-local memory.
    pub fn local(&self, len: usize) -> R<Buf<'_>> {
        unsafe {
            let info = vk::BufferCreateInfo::default().size(len as u64).usage(BUF_USE);
            let buf = vkerr("vkCreateBuffer", self.dev.create_buffer(&info, None))?;
            let mut b = Buf { gpu: self, buf, mem: vk::DeviceMemory::null() };
            let req = self.dev.get_buffer_memory_requirements(buf);
            let ty = self.memory_type(req.memory_type_bits, &[vk::MemoryPropertyFlags::DEVICE_LOCAL])?;
            let info = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
            b.mem = vkerr("allocating GPU memory", self.dev.allocate_memory(&info, None))?;
            vkerr("binding GPU memory", self.dev.bind_buffer_memory(buf, b.mem, 0))?;
            Ok(b)
        }
    }

    /// Let the GPU use existing RAM in place. The RAM must outlive the buffer.
    pub unsafe fn share(&self, ptr: *mut u8, len: usize) -> R<Buf<'_>> {
        assert!(ptr as usize % PAGE == 0 && len % PAGE == 0);
        let kind = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        unsafe {
            let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(kind);
            let info = vk::BufferCreateInfo::default().size(len as u64).usage(BUF_USE).push_next(&mut ext);
            let buf = vkerr("vkCreateBuffer", self.dev.create_buffer(&info, None))?;
            let mut b = Buf { gpu: self, buf, mem: vk::DeviceMemory::null() };
            let req = self.dev.get_buffer_memory_requirements(buf);
            let mut props = vk::MemoryHostPointerPropertiesEXT::default();
            let f = self.import.fp().get_memory_host_pointer_properties_ext;
            vkerr("checking shared RAM", f(self.dev.handle(), kind, ptr.cast(), &mut props).result())?;
            let both = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let ty = self.memory_type(req.memory_type_bits & props.memory_type_bits, &[both | vk::MemoryPropertyFlags::HOST_CACHED, both])?;
            if req.size > len as u64 {
                return Err("shared RAM is too small for the driver".into());
            }
            let mut imp = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(kind).host_pointer(ptr.cast());
            let info = vk::MemoryAllocateInfo::default().allocation_size(len as u64).memory_type_index(ty).push_next(&mut imp);
            b.mem = vkerr("sharing RAM with the GPU", self.dev.allocate_memory(&info, None))?;
            vkerr("binding shared RAM", self.dev.bind_buffer_memory(buf, b.mem, 0))?;
            Ok(b)
        }
    }
}

/// GPU-side times of one batch, in seconds.
#[derive(Default, Clone, Copy)]
pub struct GpuTimes {
    pub upload: f64,
    pub hash: f64,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Input {
    /// The shader reads the shared RAM itself. No copy.
    InPlace,
    /// Copy to GPU memory first. Right for a card on PCIe.
    Copy,
}

/// Everything needed to hash one batch at a time. Drops safely while busy.
pub struct Lane<'g> {
    gpu: &'g Gpu,
    pub batch: usize,
    levels: Vec<(u32, u32, u32)>, // (source word, target word, parents)
    top: (u64, usize),            // byte offset and count of the values sent back
    data: Option<Buf<'g>>,
    cvs: Buf<'g>,
    result: Buf<'g>,
    result_ram: Ram, // after `result`, so that it is freed later
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    desc: vk::DescriptorPool,
    set: vk::DescriptorSet,
    query: vk::QueryPool,
}

impl<'g> Lane<'g> {
    pub fn new(gpu: &'g Gpu, batch: usize, input: Input) -> R<Lane<'g>> {
        assert!(batch.is_power_of_two() && batch >= PAGE);
        let chunks = batch / CHUNK;
        let (mut n, mut at, mut levels) = (chunks as u32, 0u32, vec![]);
        while n as usize > HOST_CVS {
            let next = at + n * 8;
            n /= 2;
            levels.push((at, next, n));
            at = next;
        }
        let d = &gpu.dev;
        unsafe {
            let result_ram = Ram::new(HOST_CVS * 32);
            let result = gpu.share(result_ram.ptr, result_ram.len)?;
            let cvs = gpu.local(chunks * 64)?;
            let data = if input == Input::Copy { Some(gpu.local(batch)?) } else { None };
            // Created as null first, so that an early return still cleans up.
            let mut l = Lane {
                gpu, batch, levels, top: (at as u64 * 4, n as usize), data, cvs, result, result_ram,
                pool: vk::CommandPool::null(), cmd: vk::CommandBuffer::null(), fence: vk::Fence::null(),
                desc: vk::DescriptorPool::null(), set: vk::DescriptorSet::null(), query: vk::QueryPool::null(),
            };
            let info = vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            l.pool = vkerr("command pool", d.create_command_pool(&info, None))?;
            l.cmd = vkerr("command buffer", d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(l.pool).command_buffer_count(1)))?[0];
            l.fence = vkerr("fence", d.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None))?;
            let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(2)];
            l.desc = vkerr("descriptor pool", d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None))?;
            let layouts = [gpu.set_layout];
            l.set = vkerr("descriptor set", d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(l.desc).set_layouts(&layouts)))?[0];
            l.query = vkerr("query pool", d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(4), None))?;
            Ok(l)
        }
    }

    /// Start hashing one full batch. `src` must stay untouched until `wait`.
    pub unsafe fn submit(&self, src: &Buf, index: u64) -> R<()> {
        let (d, c) = (&self.gpu.dev, self.cmd);
        let input = self.data.as_ref().map_or(src.buf, |b| b.buf);
        let stamp = |i| unsafe { d.cmd_write_timestamp(c, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.query, i) };
        let barrier = |from, access, to, to_access| {
            let m = [vk::MemoryBarrier::default().src_access_mask(access).dst_access_mask(to_access)];
            unsafe { d.cmd_pipeline_barrier(c, from, to, vk::DependencyFlags::empty(), &m, &[], &[]) };
        };
        use vk::{AccessFlags as A, PipelineStageFlags as S};
        unsafe {
            let infos = [input, self.cvs.buf].map(|b| [vk::DescriptorBufferInfo::default().buffer(b).range(vk::WHOLE_SIZE)]);
            let writes = [0, 1].map(|i| {
                vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&infos[i])
            });
            d.update_descriptor_sets(&writes, &[]);
            vkerr("starting commands", d.begin_command_buffer(c, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)))?;
            d.cmd_reset_query_pool(c, self.query, 0, 4);
            stamp(0);
            if let Some(b) = &self.data {
                d.cmd_copy_buffer(c, src.buf, b.buf, &[vk::BufferCopy::default().size(self.batch as u64)]);
                barrier(S::TRANSFER, A::TRANSFER_WRITE, S::COMPUTE_SHADER, A::SHADER_READ);
            }
            stamp(1);
            let chunks = (self.batch / CHUNK) as u32;
            let first = index * chunks as u64;
            let run = |pipe, group, push: [u32; 5]| {
                let bytes: Vec<u8> = push.iter().flat_map(|v| v.to_ne_bytes()).collect();
                d.cmd_bind_pipeline(c, vk::PipelineBindPoint::COMPUTE, pipe);
                d.cmd_push_constants(c, self.gpu.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
                d.cmd_dispatch(c, push[2].div_ceil(group), 1, 1);
            };
            d.cmd_bind_descriptor_sets(c, vk::PipelineBindPoint::COMPUTE, self.gpu.layout, 0, &[self.set], &[]);
            run(self.gpu.chunks.get(), self.gpu.group.get(), [first as u32, (first >> 32) as u32, chunks, 0, 0]);
            for &(from, to, n) in &self.levels {
                barrier(S::COMPUTE_SHADER, A::SHADER_WRITE, S::COMPUTE_SHADER, A::SHADER_READ | A::SHADER_WRITE);
                run(self.gpu.parents, GROUP, [0, 0, n, from, to]);
            }
            barrier(S::COMPUTE_SHADER, A::SHADER_WRITE, S::TRANSFER, A::TRANSFER_READ);
            stamp(2);
            let region = [vk::BufferCopy::default().src_offset(self.top.0).size(self.top.1 as u64 * 32)];
            d.cmd_copy_buffer(c, self.cvs.buf, self.result.buf, &region);
            barrier(S::TRANSFER, A::TRANSFER_WRITE, S::HOST, A::HOST_READ);
            stamp(3);
            vkerr("ending commands", d.end_command_buffer(c))?;
            vkerr("resetting fence", d.reset_fences(&[self.fence]))?;
            let cmds = [c];
            let r = d.queue_submit(self.gpu.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], self.fence);
            if r.is_err() {
                // Leave the fence signalled, or the next wait would hang.
                let _ = d.queue_submit(self.gpu.queue, &[], self.fence);
            }
            vkerr("starting the shader", r)
        }
    }

    pub fn wait(&self) -> R<()> {
        vkerr("GPU work", unsafe { self.gpu.dev.wait_for_fences(&[self.fence], true, 20_000_000_000) })
    }

    /// The values left after the GPU's share of the tree. Call after `wait`.
    pub fn values(&self) -> &[u8] {
        &self.result_ram.bytes()[..self.top.1 * 32]
    }

    pub fn times(&self) -> R<GpuTimes> {
        let mut t = [0u64; 4];
        vkerr("GPU timers", unsafe { self.gpu.dev.get_query_pool_results(self.query, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) })?;
        let gap = |a: usize, b: usize| (t[b].wrapping_sub(t[a]) & self.gpu.ts_mask) as f64 * self.gpu.tick;
        Ok(GpuTimes { upload: if self.data.is_some() { gap(0, 1) } else { 0.0 }, hash: gap(1, 2) })
    }
}
impl Drop for Lane<'_> {
    fn drop(&mut self) {
        let d = &self.gpu.dev;
        unsafe {
            let _ = d.device_wait_idle();
            d.destroy_query_pool(self.query, None);
            d.destroy_descriptor_pool(self.desc, None);
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.pool, None);
        }
    }
}
