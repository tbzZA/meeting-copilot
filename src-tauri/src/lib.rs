//! Always-on-top light window, global pause hotkey, and the Python sidecar.
//!
//! Smart App Control on Windows is happier with a signed native shell than with
//! an unsigned Electron host. This crate does not auto-update. Signing the
//! installer is a release step; it is not done here.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::Mutex;

use serde::Deserialize;
use tauri::{Emitter, Manager, RunEvent, Theme, WindowEvent};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut, ShortcutState};

struct Sidecar(Mutex<Option<Child>>);

#[derive(Debug, Deserialize)]
struct FileConfig {
    #[serde(default)]
    app: AppSection,
    #[serde(default)]
    sidecar: SidecarSection,
}

#[derive(Debug, Default, Deserialize)]
struct AppSection {
    hotkey: Option<String>,
    always_on_top: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
struct SidecarSection {
    host: Option<String>,
    port: Option<u16>,
}

struct ShellSettings {
    hotkey: String,
    always_on_top: bool,
    host: String,
    port: u16,
    config: Option<PathBuf>,
}

pub fn run() {
    let settings = load_settings();
    let hotkey = settings.hotkey.clone();
    let always_on_top = settings.always_on_top;
    let host = settings.host.clone();
    let port = settings.port;

    tauri::Builder::default()
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_handler(|app, _shortcut, event| {
                    if event.state == ShortcutState::Pressed {
                        if let Some(window) = app.get_webview_window("main") {
                            let _ = window.emit("hotkey", "toggle-pause");
                        }
                    }
                })
                .build(),
        )
        .manage(Sidecar(Mutex::new(None)))
        .setup(move |app| {
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.set_theme(Some(Theme::Light));
                if always_on_top {
                    let _ = window.set_always_on_top(true);
                }
                let _ = window.eval(&format!(
                    "window.__COPILOT__ = {{ host: \"{host}\", port: {port} }};"
                ));
            }
            register_hotkey(app, &hotkey);
            spawn_sidecar(app, settings.config.as_deref());
            Ok(())
        })
        .on_window_event(|window, event| {
            if matches!(event, WindowEvent::Destroyed) {
                stop_sidecar(window.app_handle());
            }
        })
        .build(tauri::generate_context!())
        .expect("failed to start Meeting Copilot")
        .run(|app, event| {
            if matches!(event, RunEvent::Exit) {
                stop_sidecar(app);
            }
        });
}

fn register_hotkey(app: &tauri::App, spec: &str) {
    match parse_shortcut(spec) {
        Some(shortcut) => {
            if let Err(err) = app.global_shortcut().register(shortcut) {
                eprintln!("meeting-copilot: hotkey {spec} was not registered: {err}");
            }
        }
        None => eprintln!("meeting-copilot: could not parse hotkey {spec}"),
    }
}

fn spawn_sidecar(app: &tauri::App, config: Option<&Path>) {
    let mut command = python_command(config);
    command.env("PYTHONUNBUFFERED", "1");
    if let Some(root) = repo_root() {
        let mut paths = vec![root];
        if let Some(existing) = env::var_os("PYTHONPATH") {
            paths.extend(env::split_paths(&existing));
        }
        if let Ok(joined) = env::join_paths(paths) {
            command.env("PYTHONPATH", joined);
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // Keep a console from flashing over the meeting.
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    match command.spawn() {
        Ok(child) => {
            if let Some(state) = app.try_state::<Sidecar>() {
                if let Ok(mut guard) = state.0.lock() {
                    *guard = Some(child);
                }
            }
        }
        Err(err) => {
            eprintln!(
                "meeting-copilot: could not start the Python sidecar ({err}). \
                 Install the package and confirm Python is on PATH. See the README."
            );
        }
    }
}

fn stop_sidecar(app: &tauri::AppHandle) {
    let Some(state) = app.try_state::<Sidecar>() else {
        return;
    };
    let Ok(mut guard) = state.0.lock() else {
        return;
    };
    if let Some(child) = guard.as_mut() {
        let _ = child.kill();
        let _ = child.wait();
    }
    *guard = None;
}

fn python_command(config: Option<&Path>) -> Command {
    let (program, mut args) = if let Ok(program) = env::var("MEETING_COPILOT_PYTHON") {
        (program, Vec::new())
    } else if cfg!(windows) {
        ("py".to_string(), vec!["-3".to_string()])
    } else {
        ("python3".to_string(), Vec::new())
    };
    args.push("-m".to_string());
    args.push("meeting_copilot".to_string());
    if let Some(path) = config {
        args.push("--config".to_string());
        args.push(path.display().to_string());
    }
    let mut command = Command::new(program);
    command.args(args);
    command
}

fn load_settings() -> ShellSettings {
    let config = resolve_config();
    let mut settings = ShellSettings {
        hotkey: "Ctrl+Shift+Space".to_string(),
        always_on_top: true,
        host: "127.0.0.1".to_string(),
        port: 8765,
        config: config.clone(),
    };
    let Some(path) = config else {
        return settings;
    };
    let Ok(text) = fs::read_to_string(&path) else {
        return settings;
    };
    let Ok(parsed) = toml::from_str::<FileConfig>(&text) else {
        eprintln!("meeting-copilot: could not read {}", path.display());
        return settings;
    };
    if let Some(hotkey) = parsed.app.hotkey {
        if !hotkey.trim().is_empty() {
            settings.hotkey = hotkey;
        }
    }
    if let Some(always) = parsed.app.always_on_top {
        settings.always_on_top = always;
    }
    if let Some(host) = parsed.sidecar.host {
        if matches!(host.as_str(), "127.0.0.1" | "localhost" | "::1") {
            settings.host = host;
        }
    }
    if let Some(port) = parsed.sidecar.port {
        settings.port = port;
    }
    settings
}

fn resolve_config() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("MEETING_COPILOT_CONFIG") {
        let path = PathBuf::from(explicit);
        if path.is_file() {
            return Some(path);
        }
        eprintln!("meeting-copilot: MEETING_COPILOT_CONFIG is not a file");
    }
    if let Some(root) = repo_root() {
        let dev = root.join("config.toml");
        if dev.is_file() {
            return Some(dev);
        }
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let beside = dir.join("config.toml");
            if beside.is_file() {
                return Some(beside);
            }
        }
    }
    None
}

fn repo_root() -> Option<PathBuf> {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest.parent().map(Path::to_path_buf)
}

fn parse_shortcut(spec: &str) -> Option<Shortcut> {
    let mut mods = Modifiers::empty();
    let mut code: Option<Code> = None;
    for raw in spec.split('+') {
        let part = raw.trim();
        if part.is_empty() {
            continue;
        }
        match part.to_ascii_lowercase().as_str() {
            "ctrl" | "control" => mods |= Modifiers::CONTROL,
            "shift" => mods |= Modifiers::SHIFT,
            "alt" | "option" => mods |= Modifiers::ALT,
            "super" | "win" | "meta" | "cmd" | "command" => mods |= Modifiers::SUPER,
            other => code = map_code(other),
        }
    }
    let code = code?;
    if mods.is_empty() {
        Some(Shortcut::new(None, code))
    } else {
        Some(Shortcut::new(Some(mods), code))
    }
}

fn map_code(name: &str) -> Option<Code> {
    if name.len() == 1 {
        let ch = name.chars().next()?.to_ascii_uppercase();
        return letter_code(ch);
    }
    match name {
        "space" => Some(Code::Space),
        "enter" | "return" => Some(Code::Enter),
        "escape" | "esc" => Some(Code::Escape),
        "tab" => Some(Code::Tab),
        _ => None,
    }
}

fn letter_code(ch: char) -> Option<Code> {
    Some(match ch {
        'A' => Code::KeyA,
        'B' => Code::KeyB,
        'C' => Code::KeyC,
        'D' => Code::KeyD,
        'E' => Code::KeyE,
        'F' => Code::KeyF,
        'G' => Code::KeyG,
        'H' => Code::KeyH,
        'I' => Code::KeyI,
        'J' => Code::KeyJ,
        'K' => Code::KeyK,
        'L' => Code::KeyL,
        'M' => Code::KeyM,
        'N' => Code::KeyN,
        'O' => Code::KeyO,
        'P' => Code::KeyP,
        'Q' => Code::KeyQ,
        'R' => Code::KeyR,
        'S' => Code::KeyS,
        'T' => Code::KeyT,
        'U' => Code::KeyU,
        'V' => Code::KeyV,
        'W' => Code::KeyW,
        'X' => Code::KeyX,
        'Y' => Code::KeyY,
        'Z' => Code::KeyZ,
        _ => return None,
    })
}
