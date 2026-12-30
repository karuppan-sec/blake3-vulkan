mod engine;
mod vulkan;

use blake3::Hasher;
use engine::{Engine, Stages, hash_file, hash_ram};
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;
use vulkan::{Buf, Gpu, Input, Lane, R, Ram, Vulkan};

const MIB: usize = 1 << 20;

/// Copy of the printed results (--out).
static LOG: Mutex<Option<File>> = Mutex::new(None);
fn say(line: std::fmt::Arguments) {
    println!("{line}");
    if let Some(f) = LOG.lock().unwrap().as_mut() {
        let _ = writeln!(f, "{line}");
    }
}
macro_rules! say { ($($t:tt)*) => { say(format_args!($($t)*)) }; }

const HELP: &str = "\
b3vulkan - BLAKE3 in GPU shaders, checked against the official Rust code

  b3vulkan bench [FILE]   compare the CPU and every GPU (read-only)
  b3vulkan tune           find what limits each GPU, and its fastest shader
  b3vulkan hash FILE...   print BLAKE3 hashes (same as b3sum), first GPU
  b3vulkan test           check every GPU against the official code

Options:
  --out FILE    also save the results to FILE
  --gpu TEXT    only GPUs whose name contains TEXT
  --runs N      runs per test, best one is reported (default 3)
  --ram-mb N    data size for the memory tests (default 1024)
  --batch-mb N  batch size, a power of two (default 32)
  --readers N   reader threads (default 4; use 1 for a hard drive)
  --software 1  also use CPU renderers (testing only)
";

struct Opt {
    runs: usize,
    ram: usize,
    batch: usize,
    readers: usize,
    software: bool,
    gpu: String,
    files: Vec<PathBuf>,
}

fn main() {
    if let Err(e) = run() {
        say!("ERROR: {e}");
        std::process::exit(1);
    }
}

fn run() -> R<()> {
    let mut args = std::env::args_os().skip(1);
    let cmd = args.next().unwrap_or_default().to_string_lossy().into_owned();
    let mut o = Opt { runs: 3, ram: 1024, batch: 32, readers: 4, software: false, gpu: String::new(), files: vec![] };
    while let Some(a) = args.next() {
        let name = a.to_string_lossy().into_owned();
        if !name.starts_with("--") {
            o.files.push(a.into());
            continue;
        }
        let v = args.next().ok_or(format!("{name} needs a value"))?;
        if name == "--out" {
            *LOG.lock().unwrap() = Some(File::create(&v).map_err(|e| format!("{}: {e}", v.display()))?);
            continue;
        }
        let text = v.to_string_lossy().into_owned();
        if name == "--gpu" {
            o.gpu = text.to_lowercase();
            continue;
        }
        let v: usize = text.parse().map_err(|_| format!("{name} needs a number"))?;
        match name.as_str() {
            "--runs" => o.runs = v.max(1),
            "--ram-mb" => o.ram = v.max(1),
            "--batch-mb" if v.is_power_of_two() && v <= 64 => o.batch = v,
            "--batch-mb" => return Err("--batch-mb must be a power of two, 64 at most".into()),
            "--readers" => o.readers = v.clamp(1, 32),
            "--software" => o.software = v != 0,
            _ => return Err(format!("unknown option {name}")),
        }
    }
    o.batch *= MIB;
    if !matches!(cmd.as_str(), "bench" | "tune" | "reads" | "hash" | "test") {
        print!("{HELP}");
        return Ok(());
    }
    let log = cmd != "hash";
    if log {
        say!("Looking for GPUs..."); // logged first, so that a driver crash leaves a trace
    }
    let vk = Vulkan::new()?;
    let mut gpus = vec![];
    for d in vk.gpus(o.software)? {
        // One broken driver must not stop the other GPU.
        match vk.open(d) {
            Ok(g) if g.name.to_lowercase().contains(&o.gpu) => gpus.push(g),
            Ok(_) => {}
            Err(e) => say!("  Skipped {e}"),
        }
    }
    if cmd == "hash" {
        gpus.truncate(1);
    }
    let mut good = vec![];
    for g in gpus {
        if log {
            say!("  {} ({}): self-test...", g.name, if g.integrated { "built into the CPU, shares RAM" } else { "separate card" });
        }
        self_test(&g)?;
        good.push(g);
    }
    if good.is_empty() {
        return Err("no usable Vulkan GPU found".into());
    }
    match cmd.as_str() {
        "bench" => bench(&good, &o),
        "reads" => good.iter().try_for_each(|g| reads(g, &o)),
        "tune" => good.iter().try_for_each(|g| tune(g, &o)),
        "hash" => hash(&good[0], &o),
        _ => {
            say!("PASS: every GPU above matches the official BLAKE3 code");
            Ok(())
        }
    }
}

/// Fast repeatable filler (xorshift); not for security.
fn fill(buf: &mut [u8]) {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for c in buf.chunks_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        c.copy_from_slice(&x.to_le_bytes()[..c.len()]);
    }
}

fn best_input(g: &Gpu) -> Input {
    if g.integrated { Input::InPlace } else { Input::Copy }
}
fn lanes(g: &Gpu, n: usize, batch: usize, input: Input) -> R<Vec<Lane<'_>>> {
    (0..n).map(|_| Lane::new(g, batch, input)).collect()
}
/// The GPU's views of consecutive batches of `ram`.
fn share<'g>(g: &'g Gpu, ram: &Ram, batch: usize) -> R<Vec<Buf<'g>>> {
    (0..ram.len / batch).map(|i| unsafe { g.share(ram.ptr.add(i * batch), batch) }).collect()
}

/// Compare the GPU with the official code before any result is trusted.
fn self_test(g: &Gpu) -> R<()> {
    let mut ram = Ram::new(5 * MIB + 65536);
    fill(ram.bytes_mut());
    for input in [Input::InPlace, Input::Copy] {
        for (batch, sizes) in [
            (65536, &[65537usize, 131072, 131073, 458753, 720000][..]),
            (MIB, &[MIB + 1, 2 * MIB, 3 * MIB + 1023, 5 * MIB, 5 * MIB + 1025][..]),
        ] {
            let l = lanes(g, 3, batch, input)?;
            let parts = share(g, &ram, batch)?;
            for &len in sizes {
                let data = &ram.bytes()[..len];
                let (want, got) = (blake3::hash(data), hash_ram(&l, &parts, data, None)?);
                if got != want {
                    return Err(format!("{} SELF-TEST FAILED at {len} bytes: do not use its results\n  GPU      {got}\n  official {want}", g.name));
                }
            }
        }
    }
    Ok(())
}

fn hash(g: &Gpu, o: &Opt) -> R<()> {
    let n = o.readers + 4;
    let mut bufs: Vec<Ram> = (0..n).map(|_| Ram::new(o.batch)).collect();
    let l = lanes(g, n, o.batch, best_input(g))?;
    let views = bufs.iter().map(|b| unsafe { g.share(b.ptr, b.len) }).collect::<R<Vec<_>>>()?;
    let mut failed = false;
    for f in &o.files {
        match hash_file(f, Engine::Gpu(&l, &views), &mut bufs, o.readers, None) {
            Ok(h) => println!("{h}  {}", f.display()),
            Err(e) => {
                eprintln!("ERROR: {e}");
                failed = true;
            }
        }
    }
    if failed { Err("some files could not be hashed".into()) } else { Ok(()) }
}

fn best<T>(runs: usize, mut f: impl FnMut() -> R<T>) -> R<(f64, T)> {
    let mut best: Option<(f64, T)> = None;
    for _ in 0..runs {
        let t = Instant::now();
        let v = f()?;
        let s = t.elapsed().as_secs_f64();
        if best.as_ref().is_none_or(|b| s < b.0) {
            best = Some((s, v));
        }
    }
    Ok(best.unwrap())
}

struct Speed {
    bytes: f64,
    base: f64,
    digest: Option<blake3::Hash>,
}
impl Speed {
    fn new(title: &str, bytes: usize) -> Speed {
        say!("\n{title}\n  {:<52}{:>8}{:>10}{:>11}\n  {}", "Speed", "GB/s", "Relative", "ms", "-".repeat(81));
        Speed { bytes: bytes as f64, base: 0.0, digest: None }
    }
    /// The first row is the 1.00x reference.
    fn row(&mut self, name: &str, secs: f64, h: blake3::Hash) -> R<()> {
        let speed = self.bytes / secs / 1e9;
        if self.base == 0.0 {
            self.base = speed;
        }
        say!("  {name:<52}{speed:>8.2}{:>9.2}x{:>11.1}", speed / self.base, secs * 1e3);
        if *self.digest.get_or_insert(h) != h {
            return Err(format!("HASH MISMATCH in '{name}': {h}"));
        }
        Ok(())
    }
}

fn stage_head() {
    say!("\n  {:<40}{:>9}{:>9}{:>9}{:>9}{:>9}{:>9}\n  {}", "Stages in ms, one batch at a time", "Wait SSD", "Copy", "Hash", "Merge", "Other", "TOTAL", "-".repeat(94));
}
fn stage_row(name: &str, total: f64, s: &Stages, copied: bool) {
    let ms = |v: f64| format!("{:>9.1}", v * 1e3);
    let copy = if copied { ms(s.upload) } else { format!("{:>9}", "none") };
    let other = total - s.sum() + s.other_gpu;
    say!("  {name:<40}{}{copy}{}{}{}{}", ms(s.wait_read), ms(s.hash), ms(s.merge), ms(other), ms(total));
}

fn bench(gpus: &[Gpu], o: &Opt) -> R<()> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let cpu = format!("CPU, official BLAKE3, {threads} threads");
    {
        let len = (o.ram * MIB).next_multiple_of(o.batch).max(2 * o.batch);
        let mut ram = Ram::new(len);
        fill(ram.bytes_mut());
        let mut t = Speed::new(&format!("MEMORY TEST: {} MiB already in RAM, no SSD involved", len / MIB), len);
        let (s, h) = best(o.runs, || Ok(Hasher::new().update_rayon(ram.bytes()).finalize()))?;
        t.row(&cpu, s, h)?;
        let mut rows = vec![];
        for g in gpus {
            let parts = share(g, &ram, o.batch)?;
            for input in [Input::InPlace, Input::Copy] {
                let l = lanes(g, 4, o.batch, input)?;
                let name = format!("{}, {}", short(&g.name), if input == Input::Copy { "copy first" } else { "reads RAM directly" });
                let (s, h) = best(o.runs, || hash_ram(&l, &parts, ram.bytes(), None))?;
                t.row(&name, s, h)?;
                let (s, (h, st)) = best(o.runs, || {
                    let mut st = Stages::default();
                    Ok((hash_ram(&l, &parts, ram.bytes(), Some(&mut st))?, st))
                })?;
                if Some(h) != t.digest {
                    return Err(format!("HASH MISMATCH in '{name}': {h}"));
                }
                rows.push((name, s, st, input == Input::Copy));
            }
        }
        stage_head();
        for (name, s, st, copied) in &rows {
            stage_row(name, *s, st, *copied);
        }
    }

    let Some(path) = o.files.first() else { return Ok(()) };
    let size = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?.len();
    let n = o.readers + 4;
    let mut bufs: Vec<Ram> = (0..n).map(|_| Ram::new(o.batch)).collect();
    let mut t = Speed::new(&format!("FILE TEST: {} ({:.2} GB)", path.display(), size as f64 / 1e9), size as usize);
    let mut rows = vec![];
    let (s, h) = best(o.runs, || hash_file(path, Engine::Cpu, &mut bufs, o.readers, None))?;
    t.row(&cpu, s, h)?;
    let (s, (_, st)) = best(o.runs, || {
        let mut st = Stages::default();
        Ok((hash_file(path, Engine::Cpu, &mut bufs, o.readers, Some(&mut st))?, st))
    })?;
    rows.push((cpu.clone(), s, st, false));
    for g in gpus {
        let input = best_input(g);
        let l = lanes(g, n, o.batch, input)?;
        let views = bufs.iter().map(|b| unsafe { g.share(b.ptr, b.len) }).collect::<R<Vec<_>>>()?;
        let name = format!("{}, {}", short(&g.name), if input == Input::Copy { "copy first" } else { "reads RAM directly" });
        let (s, h) = best(o.runs, || hash_file(path, Engine::Gpu(&l, &views), &mut bufs, o.readers, None))?;
        t.row(&name, s, h)?;
        let (s, (h, st)) = best(o.runs, || {
            let mut st = Stages::default();
            Ok((hash_file(path, Engine::Gpu(&l, &views), &mut bufs, o.readers, Some(&mut st))?, st))
        })?;
        if Some(h) != t.digest {
            return Err(format!("HASH MISMATCH in '{name}': {h}"));
        }
        rows.push((name, s, st, input == Input::Copy));
    }
    stage_head();
    for (name, s, st, copied) in &rows {
        stage_row(name, *s, st, *copied);
    }
    say!("\n  All methods agree. BLAKE3:\n  {}", t.digest.unwrap());
    Ok(())
}

/// Time each chunk shader variant with the GPU's own timers.
fn tune(g: &Gpu, o: &Opt) -> R<()> {
    let len = (o.ram * MIB).next_multiple_of(o.batch).max(2 * o.batch);
    let mut ram = Ram::new(len);
    fill(ram.bytes_mut());
    let want = Hasher::new().update_rayon(ram.bytes()).finalize();
    let parts = share(g, &ram, o.batch)?;
    let direct = lanes(g, 1, o.batch, Input::InPlace)?;
    let copied = lanes(g, 1, o.batch, Input::Copy)?;
    let time = |l: &[Lane], check: Option<&str>| -> R<f64> {
        let mut best = f64::MAX;
        for _ in 0..o.runs.max(5) {
            let mut st = Stages::default();
            let h = hash_ram(l, &parts, ram.bytes(), Some(&mut st))?;
            if let (Some(name), true) = (check, h != want) {
                return Err(format!("HASH MISMATCH in '{name}': {h}"));
            }
            best = best.min(st.hash);
        }
        Ok(best)
    };

    say!("\nTUNING: {} ({} MiB, subgroup sizes {} to {})", g.name, len / MIB, g.subgroups.0, g.subgroups.1);
    let old: &[u8] = include_bytes!("chunks.spv");
    let scalar: &[u8] = include_bytes!("scalar.spv");
    let vec4: &[u8] = include_bytes!("scalar4.spv");
    let noread: &[u8] = include_bytes!("noread.spv");
    let readonly: &[u8] = include_bytes!("readonly.spv");
    let clock: &[u8] = include_bytes!("clock.spv");
    let sizes: Vec<Option<u32>> = std::iter::once(None)
        .chain([32, 64].into_iter().filter(|s| (g.subgroups.0..=g.subgroups.1).contains(s) && g.subgroups.0 < g.subgroups.1).map(Some))
        .collect();

    let (usual, usual_group) = (g.chunks.get(), g.group.replace(64)); // these shaders use groups of 64
    say!("\n  Plain integer speed (no memory reads)\n  {:<36}{:>10}{:>24}", "Subgroup size", "ms", "billion operations/s");
    for &s in &sizes {
        g.chunks.set(g.pipeline(clock, s)?);
        let t = time(&direct, None)?;
        let ops = (len / 1024) as f64 * 256.0 * 64.0 * 3.0;
        say!("  {:<36}{:>10.1}{:>24.0}", size_name(s), t * 1e3, ops / t / 1e9);
    }

    say!("\n  {:<30}{:<16}{:>12}{:>9}{:>16}{:>9}", "Shader", "Subgroup size", "RAM: ms", "GB/s", "GPU memory: ms", "GB/s");
    say!("  {}", "-".repeat(92));
    for (name, spv, hashes) in [
        ("Hash, original", old, true),
        ("Hash, no arrays", scalar, true),
        ("Hash, no arrays, 4-word reads", vec4, true),
        ("Hash maths only, no reads", noread, false),
        ("Reads only, no hashing", readonly, false),
    ] {
        for &s in &sizes {
            let check = hashes.then_some(name);
            let row = || -> R<(f64, f64)> {
                g.chunks.set(g.pipeline(spv, s)?);
                Ok((time(&direct, check)?, time(&copied, check)?))
            };
            let (a, b) = match row() {
                Ok(v) => v,
                Err(e) => {
                    say!("  {name:<30}{:<16}FAILED: {e}", size_name(s));
                    continue;
                }
            };
            let gbs = |t: f64| len as f64 / t / 1e9;
            say!("  {name:<30}{:<16}{:>12.1}{:>9.2}{:>16.1}{:>9.2}", size_name(s), a * 1e3, gbs(a), b * 1e3, gbs(b));
        }
    }
    g.chunks.set(usual);
    g.group.set(usual_group);
    Ok(())
}
/// Compare ways of reading the data. See tools/gen_reads.py for the names.
fn reads(g: &Gpu, o: &Opt) -> R<()> {
    macro_rules! shaders { ($($n:literal)*) => { [$(($n, &include_bytes!(concat!("reads/", $n, ".spv"))[..])),*] }; }
    let variants = shaders!("r1_0" "r1_8" "r1_16" "r1_32" "r2_0" "r2_8" "r2_16" "r2_32" "r4_0" "r4_8" "r4_16" "r4_32"
        "r8_0" "r8_8" "r8_16" "r8_32" "s2" "s4" "s8" "s16");
    let len = (o.ram * MIB).next_multiple_of(o.batch).max(2 * o.batch);
    let mut ram = Ram::new(len);
    fill(ram.bytes_mut());
    let (cpu, want) = best(o.runs, || Ok(Hasher::new().update_rayon(ram.bytes()).finalize()))?;
    let parts = share(g, &ram, o.batch)?;
    // A separate card should hash from its own memory, so test it there.
    let l = lanes(g, 1, o.batch, best_input(g))?;
    let size = (g.subgroups.0 < g.subgroups.1 && (g.subgroups.0..=g.subgroups.1).contains(&32)).then_some(32);
    let place = if g.integrated { "RAM, no copy" } else { "GPU memory, copy not counted" };
    say!("\nREAD PATTERNS: {} ({} MiB in {place})", g.name, len / MIB);
    say!("  For comparison: CPU, whole hash {:.1} ms, {:.2} GB/s", cpu * 1e3, len as f64 / cpu / 1e9);
    say!("\n  {:<54}{:>9}{:>9}\n  {}", "Method", "ms", "GB/s", "-".repeat(72));
    let test = |name: &str| {
        let r = best(o.runs.max(5), || {
            let mut st = Stages::default();
            let h = hash_ram(&l, &parts, ram.bytes(), Some(&mut st))?;
            if h == want { Ok(st.hash) } else { Err(format!("wrong hash {h}")) }
        });
        match r {
            Ok((_, t)) => say!("  {name:<54}{:>9.1}{:>9.2}", t * 1e3, len as f64 / t / 1e9),
            Err(e) => say!("  {name:<54} FAILED: {e}"),
        }
    };
    // The first and last rows are the same shader: they show how much the results drift.
    let (usual, usual_group) = (g.chunks.get(), g.group.get());
    test("Current default (start)");
    for (id, spv) in variants {
        let name = match id.strip_prefix('r').and_then(|r| r.split_once('_')) {
            Some((a, l)) => {
                let a: u32 = a.parse().unwrap();
                format!("{:>3} bytes at a time, {}", a * 64, if l == "0" { "no thread cap".into() } else { format!("thread cap {l} KB") })
            }
            None => format!("Team read, {} bytes per chunk", id[1..].parse::<u32>().unwrap() * 64),
        };
        match g.pipeline(spv, size) {
            Ok(p) => {
                g.chunks.set(p);
                g.group.set(32);
                test(&format!("{name}  [{id}]"));
            }
            Err(e) => say!("  {name:<54} FAILED: {e}"),
        }
    }
    g.chunks.set(usual);
    g.group.set(usual_group);
    test("Current default (end)");
    Ok(())
}
fn size_name(s: Option<u32>) -> String {
    s.map_or("driver's choice".into(), |v| v.to_string())
}

fn short(name: &str) -> String {
    let s = name.replace("NVIDIA GeForce ", "").replace("AMD ", "").replace("(TM)", "").replace(" Laptop GPU", "").replace(" Graphics", "");
    s.chars().take(28).collect()
}
