use ds4_io as _;
use std::{fs::File, io::Write, os::fd::AsRawFd};
extern "C" {
    fn ds4_cache_init(mib: u32);
    fn ds4_cache_read(off: u64, n: u64, dst: *mut u8) -> i32;
    fn ds4_cache_store(off: u64, n: u64, src: *const u8);
    fn ds4_pf_submit(fd: i32, off: u64, n: u64) -> i32;
    fn ds4_pf_take(off: u64, n: u64, dst: *mut u8) -> i32;
    fn ds4_pf_clear();
}
#[test]
fn prefetch_to_stage_and_cache() {
    const PART: usize = 4_718_592;
    let path = std::env::temp_dir().join(format!("ds4-pf-cache-{}", std::process::id()));
    let mut f = File::options()
        .create_new(true)
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    std::fs::remove_file(path).unwrap();
    let data: Vec<u8> = (0..(PART * 4 + 4096)).map(|i| (i % 251) as u8).collect();
    f.write_all(&data).unwrap();
    let mut buf = vec![0; PART * 2];
    unsafe {
        ds4_cache_init(512);
        for (start, len) in [(13, PART), (PART + 23, PART * 2), (PART * 3 + 4095, PART)] {
            let (off, n) = (start as u64, len as u64);
            assert_eq!(ds4_cache_read(off, n, buf.as_mut_ptr()), 0);
            assert_eq!(ds4_pf_submit(f.as_raw_fd(), off, n), 1);
            assert_eq!(ds4_pf_take(off, n, buf.as_mut_ptr()), 1);
            assert!(buf[..len] == data[start..start + len]);
            ds4_cache_store(off, n, buf.as_ptr());
            buf.fill(0);
            assert_eq!(ds4_cache_read(off, n, buf.as_mut_ptr()), 1);
            assert!(buf[..len] == data[start..start + len]);
        }
        ds4_pf_clear();
        ds4_cache_init(0);
        assert_eq!(ds4_cache_read(13, PART as u64, buf.as_mut_ptr()), 0);
    }
}
