# BLAKE3 hashing in Vulkan compute shaders: 7x faster than our first version, 1.36x faster than a 16-thread CPU, for data in RAM

A BLAKE3 hasher that runs in Vulkan compute shaders on AMD and NVIDIA GPUs. It gives the same hashes as the official `b3sum`.

Our first version was slow: an integrated Radeon 780M reached 7.9 GB/s, while the CPU beside it did 42. The maths was never the problem. **The slow part was how the GPU read memory.** Three changes fixed that.

**The 7x is against our own first version. Against a 16-thread CPU running the official code, the final version is 1.36x faster, and only when the data is already in RAM.**

| Whole hash, 1 GiB already in RAM | GB/s | Against the CPU, 16 threads |
|---|---|---|
| Radeon 780M, first version | 7.9 | 0.19x |
| Radeon 780M, 32 threads in lockstep instead of 64 | 17.2 | 0.42x |
| **Radeon 780M, plus a thread cap and 128-byte reads** | **56.0** | **1.36x** |
| CPU, official BLAKE3, 16 threads | 41.2 | 1.00x |
| CPU, official BLAKE3, 1 thread | 6.1 | 0.15x |
| RTX 4050 Mobile, including the PCIe copy | 12.3 | 0.30x |

The hashing step alone, without copying or the final merging:

| Hashing step, 1 GiB | GB/s | Against the CPU, 16 threads |
|---|---|---|
| RTX 4050 Mobile, data already in its own memory | 158 | 3.7x |
| Radeon 780M, data in RAM | 63 | 1.5x |
| CPU, official BLAKE3, 16 threads (whole hash) | 43 | 1.0x |

> **Unofficial and experimental.** This is not from the BLAKE3 team and has had no security review. For files on a normal SSD it is **not** faster than `b3sum`. See [Where it helps](#where-it-helps-and-where-it-does-not).

## The problem

BLAKE3 splits data into 1 KiB chunks that can be hashed independently, so a GPU can hash thousands at once. Each GPU thread takes one chunk and reads it 64 bytes at a time.

With no limit, about 12,000 threads run at once on the 780M. That is 12,000 places in RAM being read in small pieces, with about 12 MB of chunks open. The GPU's L2 cache is 2 MB.

We timed each part separately to find the slow one:

| Radeon 780M, 1 GiB | 64 threads in lockstep (driver default) | 32 threads in lockstep |
|---|---|---|
| Hash maths only, no memory reads | 11 ms | 11 ms |
| Memory reads only, no hashing | 94 ms | 29 ms |
| Both | 127 ms | 48 ms |

The maths took the same time either way. Only the reads changed.

## The fix

**1. Ask for 32 threads in lockstep.** The AMD driver chose 64. In Vulkan, set `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` to 32.

**2. Cap the running threads.** Each group of 32 threads reserves 16 KiB of shared memory that it never uses. Only two groups then fit on each SIMD unit, so about 1,536 threads run at once instead of 12,000.

```glsl
layout(local_size_x = 32) in;
shared uint unused_space[4096]; // 16 KiB

void main() {
    // Never true, but the compiler cannot know that, so the space stays reserved.
    if (n == 0xFFFFFFFFu) {
        unused_space[first_lo % 4096u] = src;
        barrier();
        cvs[gl_GlobalInvocationID.x] = unused_space[first_hi % 4096u];
    }
    // ... the real work ...
}
```

**3. Read 128 bytes of a chunk at a time** instead of 64.

How much each one gave on the Radeon: step 1 made the whole hash 2.2x faster. Steps 2 and 3 together made it another 3.3x faster. The thread cap did most of that: on its own it took the hashing step from 19 to 60 GB/s, and the longer reads added about 5% on top.

**4. Do not copy.** An integrated GPU shares RAM with the CPU, so the shader reads the file buffer in place (`VK_EXT_external_memory_host`).

If your own compute shader reads from many scattered places and is slower than it should be, steps 1 and 2 are quick to try.

## The data

Hashing step only, 1 GiB in RAM, Radeon 780M, 32 threads in lockstep. Best of 15 runs.

| Bytes read at a time | No cap | 8 KiB reserved | 16 KiB reserved | 32 KiB reserved |
|---|---|---|---|---|
| 64 | 19.5 | 55.0 | 60.2 | 54.4 |
| **128** | 44.9 | 56.4 | **63.3** | 56.3 |
| 256 | 20.8 | 52.9 | 61.3 | 62.9 |
| 512 | 12.6 | 20.5 | 26.5 | 25.1 |

All values are GB/s. More reserved memory means fewer threads. Too many threads is bad, too few wastes the hardware, and the best point is in between.

**RTX 4050 Mobile.** A different approach won here. 32 threads load memory together into shared memory, then each hashes its own chunk. With data already in GPU memory, the hashing step went from **80 to 158 GB/s**. When the data starts in RAM, the PCIe copy hides this gain.

The output of the main runs is in [`results/`](results).

### What we got wrong

- We blamed a low GPU clock. A 100-run test gained only 9%, and a separate test showed the clock was fine.
- We blamed AMD's compiler. Rewriting the shader changed almost nothing on the Radeon.
- We did not expect the integrated GPU to pass the CPU. It did.

### What we have not proved

We did not read the GPU's cache counters. The cache explanation fits the timings and the published work below, but it is an inference.

## Where it helps, and where it does not

Everything in this table was measured on the hardware below.

| Job | Result |
|---|---|
| Hash 1 GiB that is already in RAM | **Helps.** 19 ms on the Radeon, 26 ms on 16 CPU threads |
| Hash data already in the memory of a graphics card | **Helps.** 7 ms per GiB for the hashing step on the RTX 4050 |
| Check a 6.14 GB Windows ISO on an SSD | **No gain.** 4.39 s on the Radeon, 4.41 s on the CPU. Reading the file takes 4.4 s by itself |
| Send data from RAM to a graphics card to hash it | **Worse.** 12 GB/s against 41 on the CPU, because of the PCIe copy |

Files under 32 MiB, and the last part of larger files, are hashed on the CPU. For everyday file checks, use the official `b3sum`.

## How it was done

- **The GPU** hashes the chunks and the lower levels of the tree in 32 MiB batches. **The CPU** merges the rest with the official `blake3` crate, unmodified, at commit `5598db5`. It reduces each batch to a single 32-byte value as soon as the GPU finishes it, while later batches are still being read. Only the final step, which joins those values into one hash, waits for the end of the file.
- **Every start runs a self-test** against the official crate and stops if any hash differs.
- **Files:** output matched `b3sum` for 14 sizes from 0 bytes to 335 MB, chosen around chunk and batch boundaries, and for the 6.14 GB ISO.
- **Timing:** the stage and shader tests use the GPU's own timestamps. The memory and file tables use wall-clock time. Each figure is the best run, not the average.

### Hardware

| | |
|---|---|
| CPU | AMD Ryzen 7 7840HS, 8 cores, 16 threads |
| Integrated GPU | AMD Radeon 780M, 12 compute units, 768 shaders, shares system RAM |
| Graphics card | NVIDIA GeForce RTX 4050 Mobile, 6 GB |
| RAM | 16 GB |
| OS | Windows 11 |

This is one machine. The CPU and the integrated GPU share RAM and a power budget, so your numbers will differ. **Results from other hardware are welcome**: open an issue with your `reads` output.

## Try it

You need Rust (tested with 1.97) and a current GPU driver.

```
cargo build --release

b3vulkan test             check your GPUs against the official code
b3vulkan hash FILE        print a BLAKE3 hash, same as b3sum
b3vulkan bench FILE       compare the CPU and every GPU
b3vulkan tune             find out whether maths or memory is the limit
b3vulkan reads            compare all the read patterns above
```

The program is `target/release/b3vulkan` (`b3vulkan.exe` on Windows). Input files are opened read-only.

The compiled shaders are included. To rebuild them, run `sh tools/build_shaders.sh`.

## What is already out there

None of the individual ideas here are new. We applied them to BLAKE3 and measured each step.

**BLAKE3 on GPUs**

- [Vulkan `b3sum`, BLAKE3 pull request #80](https://github.com/BLAKE3-team/BLAKE3/pull/80) by cesarb, 2020. It found that an extra memory copy was a large cost, and it beat the CPU on one older integrated GPU.
- [VectorWare, December 2026](https://www.vectorware.com/blog/beating-cuda-with-ordinary-rust/). Found the same scattered-read problem on NVIDIA hardware and fixed it with longer reads from each chunk: 103 GB/s against 31 on the CPU.
- [BLAKE3-bend](https://github.com/gunta/BLAKE3-bend/pull/2). Arranges the work so that threads running together read neighbouring memory.
- [Apple Metal version](https://github.com/servil-software-factory/BLAKE3/pull/170). Reports 111 GB/s against 35 on the CPU of an M4 Pro.

**Too many GPU threads**

- [Cache-Conscious Wavefront Scheduling](https://people.ece.ubc.ca/~aamodt/papers/tgrogers.micro2012.pdf), Rogers, O'Connor and Aamodt, 2012. Holding GPU threads back to protect the cache.
- [Occupancy explained](https://gpuopen.com/learn/occupancy-explained/), AMD GPUOpen. Warns that more threads can mean more cache thrashing when a shader is limited by memory.
- [RDNA 3: Beyond the current gen](https://gpuopen.com/presentations/2023/RDNA3_Beyond-the-current-gen-v4.pdf), AMD, 2023. General advice on 32 or 64 threads in lockstep.

**What we did not find elsewhere** is a thread cap applied to BLAKE3, which was the largest single gain on the AMD GPU. If you know of earlier work, please open an issue and we will link it.

## Limits

- Plain hashing only. There is no keyed or key-derivation mode.
- Tested on one AMD and one NVIDIA GPU, on Windows. The Linux build was tested only with a software Vulkan driver. Intel GPUs are untested.
- The defaults were tuned on this hardware and may not be best on yours. Run `reads` to check.
- The GPU must support `VK_EXT_external_memory_host`.

## Licence and credits

BLAKE3 was designed by Jack O'Connor, Jean-Philippe Aumasson, Samuel Neves and Zooko Wilcox-O'Hearn. The shaders are ported from the [official implementation](https://github.com/BLAKE3-team/BLAKE3), which is CC0-1.0 or Apache-2.0. This project is available under either [CC0-1.0](LICENSE_CC0) or [Apache-2.0](LICENSE_A2).

The code and benchmarks were developed with Claude (Anthropic).
