// Parse PTX files with ZLUDA's parser and report, per file, whether it parses cleanly and which
// errors/unsupported constructs it hits. Input: a directory of .ptx files. Output: JSON lines.
use std::{env, fs, path::Path};

fn main() {
    let dir = env::args().nth(1).expect("usage: ptx_census <dir>");
    let mut paths: Vec<_> = fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "ptx").unwrap_or(false)).collect();
    paths.sort();
    for p in paths {
        let text = match fs::read_to_string(&p) { Ok(t) => t, Err(_) => continue };
        let name = Path::new(&p).file_name().unwrap().to_string_lossy().to_string();
        let result = std::panic::catch_unwind(|| {
            let errors = ptx_parser::parse_for_errors(&text);
            let module = ptx_parser::parse_module_unchecked(&text);
            let errs: Vec<String> = errors.iter().take(40).map(|e| format!("{e:?}")).collect();
            (module.invalid_directives, module.directives.len(), errors.len(), errs)
        });
        match result {
            Ok((invalid, ndir, nerr, errs)) => println!("{}", serde_json::json!({
                "file": name, "directives": ndir, "invalid_directives": invalid,
                "errors": nerr, "error_samples": errs})),
            Err(_) => println!("{}", serde_json::json!({"file": name, "panic": true})),
        }
    }
}
