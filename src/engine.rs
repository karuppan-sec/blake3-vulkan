//! Splits input into equal power-of-two batches. Each full batch is a complete
//! BLAKE3 subtree: the shaders do its chunks and lower parents, the official
//! crate merges the rest and hashes a short last batch.
use crate::vulkan::{Buf, CHUNK, Lane, R, Ram};
use blake3::hazmat::{ChainingValue, HasherExt, Mode, left_subtree_len, merge_subtrees_non_root, merge_subtrees_root};
use blake3::{Hash, Hasher};
use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::sync::{Mutex, mpsc};
use std::time::Instant;

/// Seconds the hashing thread spent in each stage of one run.
#[derive(Default, Clone, Copy)]
pub struct Stages {
    pub wait_read: f64,
    pub upload: f64,
    pub hash: f64,
    pub other_gpu: f64,
    pub merge: f64,
}
impl Stages {
    pub fn sum(&self) -> f64 {
        self.wait_read + self.upload + self.hash + self.other_gpu + self.merge
    }
}

fn finish(lane: &Lane) -> R<ChainingValue> {
    lane.wait()?;
    let mut cvs: Vec<ChainingValue> = lane.values().chunks_exact(32).map(|c| c.try_into().unwrap()).collect();
    while cvs.len() > 1 {
        cvs = cvs.chunks_exact(2).map(|p| merge_subtrees_non_root(&p[0], &p[1], Mode::Hash)).collect();
    }
    Ok(cvs[0])
}

/// One batch alone, start to finish, adding up its stage times.
unsafe fn run_timed(lane: &Lane, src: &Buf, index: u64, st: &mut Stages) -> R<ChainingValue> {
    let t = Instant::now();
    unsafe { lane.submit(src, index)? };
    lane.wait()?;
    let wall = t.elapsed().as_secs_f64();
    let g = lane.times()?;
    st.upload += g.upload;
    st.hash += g.hash;
    st.other_gpu += (wall - g.upload - g.hash).max(0.0); // copy back, driver, wake-up
    let t = Instant::now();
    let cv = finish(lane);
    st.merge += t.elapsed().as_secs_f64();
    cv
}

fn cpu_batch(data: &[u8], offset: u64) -> ChainingValue {
    Hasher::new().set_input_offset(offset).update_rayon(data).finalize_non_root()
}

fn split(n: usize) -> usize {
    left_subtree_len((n * CHUNK) as u64) as usize / CHUNK
}
fn merge(cvs: &[ChainingValue]) -> ChainingValue {
    if cvs.len() == 1 {
        return cvs[0];
    }
    let (l, r) = cvs.split_at(split(cvs.len()));
    merge_subtrees_non_root(&merge(l), &merge(r), Mode::Hash)
}
fn root(cvs: &[ChainingValue]) -> Hash {
    let (l, r) = cvs.split_at(split(cvs.len()));
    merge_subtrees_root(&merge(l), &merge(r), Mode::Hash)
}

/// Hash data in RAM. `parts[i]` is the GPU's view of batch i. With `prof`, the
/// GPU takes one batch at a time so that its stages can be timed.
pub fn hash_ram(lanes: &[Lane], parts: &[Buf], data: &[u8], prof: Option<&mut Stages>) -> R<Hash> {
    let batch = lanes[0].batch;
    if data.len() <= batch {
        return Ok(Hasher::new().update_rayon(data).finalize());
    }
    let full = data.len() / batch;
    let mut cvs = Vec::with_capacity(full + 1);
    if let Some(st) = prof {
        for i in 0..full {
            cvs.push(unsafe { run_timed(&lanes[0], &parts[i], i as u64, st)? });
        }
    } else {
        for i in 0..full {
            let lane = &lanes[i % lanes.len()];
            if i >= lanes.len() {
                cvs.push(finish(lane)?);
            }
            unsafe { lane.submit(&parts[i], i as u64)? };
        }
        for i in cvs.len()..full {
            cvs.push(finish(&lanes[i % lanes.len()])?);
        }
    }
    if data.len() % batch != 0 {
        cvs.push(cpu_batch(&data[full * batch..], (full * batch) as u64));
    }
    Ok(root(&cvs))
}

/// Open for unbuffered reads, so that the Windows file cache is not involved.
/// Falls back to a normal open where the volume does not support that.
pub fn open_direct(path: &Path) -> io::Result<File> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
        if let Ok(f) = OpenOptions::new().read(true).custom_flags(FILE_FLAG_NO_BUFFERING).open(path) {
            return Ok(f);
        }
    }
    OpenOptions::new().read(true).open(path)
}

fn read_at(f: &File, buf: &mut [u8], pos: u64) -> io::Result<usize> {
    #[cfg(windows)]
    return std::os::windows::fs::FileExt::seek_read(f, buf, pos);
    #[cfg(unix)]
    return std::os::unix::fs::FileExt::read_at(f, buf, pos);
}

/// Fill `buf` from `pos`, expecting `want` bytes. Reads stay whole-buffer sized
/// because unbuffered I/O needs sector-aligned lengths, even at end of file.
fn read_batch(f: &File, buf: &mut [u8], pos: u64, want: usize) -> io::Result<()> {
    let mut done = 0;
    while done < want {
        match read_at(f, &mut buf[done..], pos + done as u64) {
            Ok(0) => break,
            Ok(n) => done += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    if done == want { Ok(()) } else { Err(io::Error::new(io::ErrorKind::UnexpectedEof, "file size changed during the read")) }
}

pub enum Engine<'a, 'g> {
    /// One lane and one shared view per RAM buffer.
    Gpu(&'a [Lane<'g>], &'a [Buf<'g>]),
    Cpu,
}

struct Slot {
    id: usize,
    ptr: *mut u8,
    len: usize,
}
unsafe impl Send for Slot {} // a slot has exactly one owner at a time

/// Read a file with several threads and hash it. Every engine shares this
/// reader, so the only difference is who does the hashing.
pub fn hash_file(path: &Path, engine: Engine, bufs: &mut [Ram], readers: usize, mut prof: Option<&mut Stages>) -> R<Hash> {
    let batch = bufs[0].len;
    let err = |e: io::Error| format!("{}: {e}", path.display());
    let size = std::fs::metadata(path).map_err(err)?.len();
    let batches = size.div_ceil(batch as u64);
    if batches <= 1 {
        let f = open_direct(path).map_err(err)?;
        read_batch(&f, bufs[0].bytes_mut(), 0, size as usize).map_err(err)?;
        return Ok(Hasher::new().update_rayon(&bufs[0].bytes()[..size as usize]).finalize());
    }
    let next = AtomicU64::new(0);
    let stop = AtomicBool::new(false);
    let (free_tx, free_rx) = mpsc::channel::<Slot>();
    let (full_tx, full_rx) = mpsc::channel::<Result<(Slot, u64, usize), String>>();
    for (id, b) in bufs.iter_mut().enumerate() {
        free_tx.send(Slot { id, ptr: b.ptr, len: b.len }).unwrap();
    }
    let free_rx = Mutex::new(free_rx);
    let mut cvs: Vec<Option<ChainingValue>> = vec![None; batches as usize];

    std::thread::scope(|s| -> R<()> {
        for _ in 0..readers {
            let (full_tx, next, stop, free_rx) = (full_tx.clone(), &next, &stop, &free_rx);
            s.spawn(move || {
                // Own handle per thread: Windows serialises reads on a shared one.
                let file = match open_direct(path) {
                    Ok(f) => f,
                    Err(e) => return drop(full_tx.send(Err(format!("{}: {e}", path.display())))),
                };
                loop {
                    let Ok(slot) = free_rx.lock().unwrap().recv() else { return };
                    let i = next.fetch_add(1, SeqCst);
                    if i >= batches || stop.load(SeqCst) {
                        return;
                    }
                    let pos = i * batch as u64;
                    let want = (size - pos).min(batch as u64) as usize;
                    let buf = unsafe { std::slice::from_raw_parts_mut(slot.ptr, slot.len) };
                    let msg = match read_batch(&file, buf, pos, want) {
                        Ok(()) => Ok((slot, i, want)),
                        Err(e) => Err(format!("{} at byte {pos}: {e}", path.display())),
                    };
                    if full_tx.send(msg).is_err() {
                        return;
                    }
                }
            });
        }
        drop(full_tx);

        let mut work = || -> R<()> {
            let mut flying: VecDeque<(Slot, u64)> = VecDeque::new();
            let mut left = batches;
            while left > 0 {
                let t = Instant::now();
                let msg = if flying.is_empty() { full_rx.recv().ok() } else { full_rx.try_recv().ok() };
                if let Some(st) = &mut prof {
                    st.wait_read += t.elapsed().as_secs_f64();
                }
                if let Some(msg) = msg {
                    let (slot, i, len) = msg?;
                    match &engine {
                        Engine::Gpu(lanes, views) if len == batch => {
                            let (lane, view) = (&lanes[slot.id], &views[slot.id]);
                            match &mut prof {
                                Some(st) => cvs[i as usize] = Some(unsafe { run_timed(lane, view, i, st)? }),
                                None => {
                                    unsafe { lane.submit(view, i)? };
                                    flying.push_back((slot, i));
                                    continue;
                                }
                            }
                        }
                        _ => {
                            let t = Instant::now();
                            cvs[i as usize] = Some(cpu_batch(unsafe { std::slice::from_raw_parts(slot.ptr, len) }, i * batch as u64));
                            if let Some(st) = &mut prof {
                                st.hash += t.elapsed().as_secs_f64();
                            }
                        }
                    }
                    left -= 1;
                    let _ = free_tx.send(slot);
                } else if let (Some((slot, i)), Engine::Gpu(lanes, _)) = (flying.pop_front(), &engine) {
                    cvs[i as usize] = Some(finish(&lanes[slot.id])?);
                    left -= 1;
                    let _ = free_tx.send(slot);
                } else {
                    return Err("reader threads stopped early".into());
                }
            }
            Ok(())
        };
        let result = work();
        stop.store(true, SeqCst);
        if let Engine::Gpu(lanes, _) = &engine {
            for l in *lanes {
                let _ = l.wait(); // no GPU work may outlive this call
            }
        }
        drop(free_tx); // wakes readers that wait for a slot
        result
    })?;
    let cvs: Vec<_> = cvs.into_iter().map(|c| c.expect("every batch was hashed")).collect();
    Ok(root(&cvs))
}
