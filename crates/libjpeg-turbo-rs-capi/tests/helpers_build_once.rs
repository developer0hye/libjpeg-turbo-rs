//! Tests of one file that need the same C program share one build of it.
//!
//! `capi_p4_362_compressor_reuse` failed in 6 of 20 runs because each of its
//! two tests built the program into the same folder, and one removed what the
//! other was linking against. That needs luck to show. This counts the builds.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Barrier;

mod helpers;

#[test]
fn threads_that_ask_for_one_program_get_one_build() {
    const THREADS: usize = 8;
    let builds: AtomicUsize = AtomicUsize::new(0);
    let start: Barrier = Barrier::new(THREADS);
    let paths: Vec<PathBuf> = std::thread::scope(|scope| {
        let askers: Vec<_> = (0..THREADS)
            .map(|_| {
                scope.spawn(|| {
                    start.wait();
                    let build = |_: &Path, program: &Path| {
                        builds.fetch_add(1, Ordering::Relaxed);
                        std::fs::write(program, "built").expect("write the program");
                    };
                    let path: PathBuf = helpers::build_once("probe", "one_build", build);
                    let content: String =
                        std::fs::read_to_string(&path).expect("the program is there");
                    assert_eq!(content, "built");
                    path
                })
            })
            .collect();
        askers
            .into_iter()
            .map(|asker| asker.join().expect("no build disturbs another"))
            .collect()
    });
    assert_eq!(builds.load(Ordering::Relaxed), 1, "builds of the program");
    assert!(paths.iter().all(|path: &PathBuf| path == &paths[0]));
    let _ = std::fs::remove_dir_all(paths[0].parent().expect("the build folder"));
}

/// Two programs, or one program for two libraries, do not share a folder.
#[test]
fn another_library_or_program_gets_a_folder_of_its_own() {
    let build = |_: &Path, program: &Path| std::fs::write(program, "built").expect("write");
    let paths: [PathBuf; 3] = [
        helpers::build_once("probe", "a", build),
        helpers::build_once("probe", "b", build),
        helpers::build_once("probe2", "a", build),
    ];
    for (i, path) in paths.iter().enumerate() {
        assert!(path.exists(), "{}", path.display());
        assert!(!paths[..i]
            .iter()
            .any(|p: &PathBuf| p.parent() == path.parent()));
    }
    for path in &paths {
        let _ = std::fs::remove_dir_all(path.parent().expect("the build folder"));
    }
}
