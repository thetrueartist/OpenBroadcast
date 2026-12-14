// The hook with a stand-in translator: a program that counts how often it is started.
// A program of its own (no test harness): the hook reads its settings from the environment once
// in a process, so nothing else may call it first.
#![cfg(unix)]
#[allow(dead_code)]
#[path = "../../vosen_ZLUDA/zluda/src/impl/sass_translator.rs"]
mod sass_translator;

use std::os::unix::fs::PermissionsExt;

fn main() {
    let dir = tempfile::tempdir().unwrap();
    let count = dir.path().join("starts");
    let program = dir.path().join("translator");
    // answers with its arguments and input, and exits like the translator: 0, or 3 for input "refuse"
    std::fs::write(
        &program,
        format!(
            "#!/bin/sh\necho start >> '{}'\nin=$(cat)\n[ \"$in\" = refuse ] && exit 3\nprintf '// %s\\n%s\\n' \"$*\" \"$in\"\n",
            count.display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::env::set_var("ZLUDA_SASS_PYTHON", &program);
    std::env::set_var("ZLUDA_SASS_TRANSLATOR", "translate");
    std::env::set_var("ZLUDA_SASS_TRANSLATOR_LOG", dir.path().join("log.jsonl"));
    std::env::set_var("SASSLIFT_CACHE_DIR", dir.path().join("cache"));
    let starts = || std::fs::read_to_string(&count).map(|s| s.lines().count()).unwrap_or(0);

    let first = sass_translator::rewrite_ptx("st.shared.u32 [%r1], %r2;").unwrap();
    assert_eq!(first, "// translate --stdin --shared-in-global\nst.shared.u32 [%r1], %r2;\n");
    assert_eq!(starts(), 1);
    for _ in 0..5 {
        assert_eq!(sass_translator::rewrite_ptx("st.shared.u32 [%r1], %r2;").as_deref(), Some(first.as_str()));
    }
    assert_eq!(starts(), 1, "the same input starts the translator once");
    // another input, and the same image for another kernel, are translations of their own
    assert!(sass_translator::rewrite_ptx("st.shared.u32 [%r1], %r3;").is_some());
    assert_eq!(starts(), 2);
    let k = sass_translator::translate_only(b"image", "kernel_a").unwrap();
    assert!(k.starts_with("// translate --stdin --shared-in-global --only kernel_a\n"));
    assert!(sass_translator::translate_only(b"image", "kernel_b").unwrap().contains("--only kernel_b"));
    assert_eq!(sass_translator::translate_only(b"image", "kernel_a").as_deref(), Some(k.as_str()));
    assert_eq!(starts(), 4);
    // a refusal is not kept: the translator is asked again
    assert_eq!(sass_translator::rewrite_ptx("refuse"), None);
    assert_eq!(sass_translator::rewrite_ptx("refuse"), None);
    assert_eq!(starts(), 6);
    // the log says which answers were reused
    let log = std::fs::read_to_string(dir.path().join("log.jsonl")).unwrap();
    assert_eq!(log.matches("\"status\":\"reused\"").count(), 6);
    // a kept file that was damaged is translated again
    let kept: Vec<_> = walk(&dir.path().join("cache").join("zluda-hook"));
    assert_eq!(kept.len(), 4);
    for f in &kept {
        std::fs::write(f, b"damaged").unwrap();
    }
    assert_eq!(sass_translator::rewrite_ptx("st.shared.u32 [%r1], %r2;").as_deref(), Some(first.as_str()));
    assert_eq!(starts(), 7);
    println!("a translation is made once and then reused: ok");
}

fn walk(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        if e.path().is_dir() {
            out.extend(walk(&e.path()));
        } else {
            out.push(e.path());
        }
    }
    out
}
