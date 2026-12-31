//! Tests of `tensortop run` with a real engine.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not the
// helpers in this file.
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod pty;
mod recording;

use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::process::Command;
use std::thread;

use pty::{Terminal, test_dir, wait_until};
use tt_fixtures::{Client, routed, server_command};
use tt_session::Observation;

const PROGRAM: &str = env!("CARGO_BIN_EXE_tensortop");

/// Starts `tensortop run` with these options, and with a llama-server that has these options.
fn run(dir: &Path, options: &[&str], engine_options: &[&str]) -> (Terminal, Client) {
    let (engine, standard_options, client) = server_command().unwrap();
    let standard_options: Vec<&str> = standard_options.iter().map(String::as_str).collect();
    let engine = [engine.to_str().unwrap()];
    let command = [
        &[PROGRAM, "run"],
        options,
        &engine,
        &standard_options,
        engine_options,
    ];
    (Terminal::start(dir, &command.concat()), client)
}

/// Returns the PIDs of a process's children, their children and so on.
fn descendants(pid: &str) -> Vec<String> {
    let threads = fs::read_dir(format!("/proc/{pid}/task"))
        .into_iter()
        .flatten();
    let children =
        threads.filter_map(|thread| fs::read_to_string(thread.ok()?.path().join("children")).ok());
    let children = children.collect::<String>();
    let with_descendants = |child: &str| {
        let mut all = descendants(child);
        all.insert(0, child.to_owned());
        all
    };
    children
        .split_whitespace()
        .flat_map(with_descendants)
        .collect()
}

fn wait_for_map(terminal: &Terminal) {
    wait_until("the map", || terminal.contents().is_alternate_screen());
}

fn assert_exited(pids: &[String]) {
    assert!(!pids.is_empty());
    // Orphaned processes stay zombies until the init process waits for them.
    let is_running = |pid: &String| {
        let stat = fs::read_to_string(format!("/proc/{pid}/stat")).unwrap_or_default();
        !stat.is_empty() && !stat.contains(") Z ")
    };
    assert_eq!(pids.iter().find(|pid| is_running(pid)), None);
}

/// ID of the user who ran `sudo`.
fn user() -> u32 {
    std::env::var("SUDO_UID").map_or(0, |id| id.parse().unwrap())
}

#[test]
#[ignore = "needs root and the engine"]
fn root_run_traces_the_engine_and_stops_it_at_the_end() {
    let dir = test_dir("run");
    let model = routed(&dir, 6).unwrap();
    let options = ["--record", "recording", "--engine-output", "output"];
    let model = ["-m", model.file.to_str().unwrap()];
    let (mut terminal, client) = run(&dir, &options, &model);
    wait_for_map(&terminal);
    client.wait_until_ready().unwrap();
    let engine = descendants(&terminal.pid());
    let owner = fs::metadata(format!("/proc/{}", engine[0])).unwrap().uid();
    assert_eq!((engine.len(), owner), (1, user()));
    // The probe for the end of a pass can only be attached during the first pass. These passes take
    // 1 ms, so many ends can be missing on a busy machine. The second request has all of them.
    assert!(client.complete(&[1, 2, 3], 100).unwrap());
    terminal.wait_for_text(" tokens/s ");
    assert!(client.complete(&[1, 2, 3], 100).unwrap());
    terminal.press("q");
    assert_eq!(terminal.wait_for_exit().status, "0");
    assert_exited(&engine);
    let without_sudo = match user() {
        0 => "The engine runs as root, because tensortop was not started with sudo.\n",
        _ => "",
    };
    let expected = format!(
        "{without_sudo}Started llama-server as process {}. The map appears when it loads a model.\n\
         Stopping llama-server.\nthe end",
        engine[0]
    );
    assert_eq!(terminal.final_contents().text().trim(), expected);

    let output = fs::metadata(dir.join("output")).unwrap();
    assert_eq!((output.uid(), output.mode() & 0o777), (user(), 0o600));
    let output = fs::read_to_string(dir.join("output")).unwrap();
    assert!(output.contains("listening"), "{output}");
    let all = recording::read(&dir);
    let pid = |observation: &Observation| match observation {
        Observation::Start(start) => Some(start.target.as_ref()?.pid.to_string()),
        _ => None,
    };
    assert_eq!(all.iter().filter_map(pid).collect::<Vec<_>>(), engine);
    let (mut begun, mut ended) = (Vec::new(), Vec::new());
    for observation in &all {
        match observation {
            Observation::PassBegan(begin) => begun.push(begin.call),
            Observation::PassEnded(end) => ended.push(end.call),
            _ => {}
        }
    }
    let second = &begun[begun.len() - 100..];
    assert!(second.iter().all(|call| ended.contains(call)));
}

/// The router starts an engine for the first request. Until then, the user has to see what it
/// prints, for example its address.
#[test]
#[ignore = "needs root and the engine"]
fn root_run_shows_the_engine_output_until_a_model_is_loaded() {
    let dir = test_dir("run_router");
    let models = dir.join("models");
    fs::create_dir(&models).unwrap();
    routed(&models, 5).unwrap();
    let models = ["--models-dir", models.to_str().unwrap()];
    let (mut terminal, client) = run(&dir, &[], &models);
    terminal.wait_for_text("listening on");
    assert!(!terminal.contents().is_alternate_screen());
    let mut engines = Vec::new();
    thread::scope(|scope| {
        scope.spawn(|| client.complete_with("routed-5", &[1, 2, 3], 3000).unwrap());
        wait_for_map(&terminal);
        terminal.wait_for_text(" tokens/s ");
        engines = descendants(&terminal.pid());
    });
    assert_eq!(engines.len(), 2);
    terminal.press("q");
    assert_eq!(terminal.wait_for_exit().status, "0");
    assert_exited(&engines);
    // The router also prints messages while the map is visible and while it exits.
    let text = terminal.final_contents().text();
    let end = "\nStopping llama-server.\nthe end";
    assert!(text.trim().ends_with(end), "{text}");
}

/// While no model is loaded, nothing is cut off, even if the engine prints more at once than we
/// would keep to show it later.
#[test]
#[ignore = "needs root"]
fn root_run_shows_the_complete_output_without_a_model() {
    let dir = test_dir("run_output");
    let command = [PROGRAM, "run", "sh", "-c", "sleep 2.5; seq 5000; sleep 60"];
    let terminal = Terminal::start(&dir, &command);
    terminal.wait_for_text("\n5000");
    let text = terminal.contents().text();
    let expected: String = (1..=5000).map(|number| format!("\n{number}")).collect();
    assert!(text.contains(&expected), "{text}");
    terminal.signal("INT");
    assert_eq!(terminal.wait_for_exit().status, "130");
}

#[test]
#[ignore = "needs root and the engine"]
fn root_run_reports_why_the_engine_has_failed() {
    let dir = test_dir("run_no_model");
    let (terminal, _) = run(&dir, &[], &["-m", "missing.gguf"]);
    assert_eq!(terminal.wait_for_exit().status, "1");
    let text = terminal.final_contents().text();
    for expected in [
        "Last output of llama-server:\n",
        "'missing.gguf'\n",
        "\nllama-server exited with status 1 before it loaded a model.\nthe end",
    ] {
        assert!(text.contains(expected), "{text}");
    }

    let dir = test_dir("run_killed");
    let model = routed(&dir, 6).unwrap();
    let options = ["--engine-output", "output"];
    let model = ["-m", model.file.to_str().unwrap()];
    let (mut terminal, _) = run(&dir, &options, &model);
    wait_for_map(&terminal);
    let engine = descendants(&terminal.pid());
    let killed = Command::new("kill").args(["-KILL", &engine[0]]).status();
    assert!(killed.unwrap().success());
    terminal.wait_for_text("The engine exited");
    terminal.press("q");
    assert_eq!(terminal.wait_for_exit().status, "1");
    let text = terminal.final_contents().text();
    let expected = "The output of llama-server is in output.\n\
                    llama-server was killed by signal 9.\nthe end";
    assert!(text.trim().ends_with(expected), "{text}");
}

#[test]
#[ignore = "needs root and the engine"]
fn root_engine_is_stopped_if_tensortop_is_killed() {
    // The kernel stops the engine if tensortop has no chance to do it.
    for (signal, status) in [("TERM", "143"), ("KILL", "137")] {
        let dir = test_dir(&format!("run_{signal}"));
        let model = routed(&dir, 6).unwrap();
        let (terminal, _) = run(&dir, &[], &["-m", model.file.to_str().unwrap()]);
        wait_for_map(&terminal);
        let engine = descendants(&terminal.pid());
        terminal.signal(signal);
        assert_eq!(terminal.wait_for_exit().status, status);
        wait_until("the engine to exit", || {
            !Path::new(&format!("/proc/{}/exe", engine[0])).exists()
        });
    }

    // While no model is loaded, there is no map that could handle the signal.
    let dir = test_dir("run_script");
    let command = [PROGRAM, "run", "sh", "-c", "sleep 60 & sleep 60"];
    let terminal = Terminal::start(&dir, &command);
    wait_until("the script", || descendants(&terminal.pid()).len() == 3);
    let script = descendants(&terminal.pid());
    terminal.signal("INT");
    assert_eq!(terminal.wait_for_exit().status, "130");
    assert_exited(&script);
    let text = terminal.final_contents().text();
    assert!(text.contains("Stopping sh.\nthe end"), "{text}");
}

/// The processes of this script ignore SIGTERM, so tensortop kills them after a timeout. One has its
/// own process group, and one has its own session and no parent.
#[test]
#[ignore = "needs root"]
fn root_run_stops_everything_that_a_script_has_started() {
    let script = "trap '' TERM; (setsid sleep 60 &); timeout 60 sleep 60 & sleep 60";
    let check = |way: &str| {
        let dir = test_dir(&format!("run_script_{way}"));
        let command = [PROGRAM, "run", "--record", "recording", "sh", "-c", script];
        let mut terminal = Terminal::start(&dir, &command);
        wait_until("the script", || descendants(&terminal.pid()).len() == 5);
        let started = descendants(&terminal.pid());
        if way == "closed" {
            terminal.close();
            wait_until("the end of the program", || !terminal.is_running());
        } else {
            terminal.signal("INT");
            terminal.wait_for_text("Stopping sh.");
            if way == "impatient" {
                terminal.signal("INT");
                terminal.signal("TERM");
            }
            assert_eq!(terminal.wait_for_exit().status, "130", "{way}");
        }
        assert_exited(&started);
        assert!(!dir.join("recording").exists(), "{way}");
    };
    thread::scope(|scope| {
        for way in ["interrupted", "impatient", "closed"] {
            scope.spawn(move || check(way));
        }
    });
}

/// If tensortop exits too early, the kernel only stops the script and not the engine. The `sleep`
/// ignores SIGTERM, so it takes a while to stop everything.
#[test]
#[ignore = "needs root and the engine"]
fn root_run_always_stops_the_engine_of_a_script() {
    let script = "trap '' TERM; sleep 60 & \"$@\"; true";
    let check = |way: &str| {
        let dir = test_dir(&format!("run_engine_{way}"));
        let model = routed(&dir, 6).unwrap();
        let (engine, options, _) = server_command().unwrap();
        let mut command = vec![PROGRAM, "run", "sh", "-c", script, "sh"];
        command.push(engine.to_str().unwrap());
        command.extend(options.iter().map(String::as_str));
        command.extend(["-m", model.file.to_str().unwrap()]);
        let terminal = Terminal::start(&dir, &command);
        wait_for_map(&terminal);
        let started = descendants(&terminal.pid());
        assert_eq!(started.len(), 3, "{way}");
        if way == "blocked" {
            terminal.stop_reading();
            terminal.signal("TERM");
        } else {
            terminal.signal("INT");
            terminal.wait_for_text("Stopping sh.");
            terminal.signal("INT");
        }
        wait_until("the end of the program", || !terminal.is_running());
        assert_exited(&started);
    };
    thread::scope(|scope| {
        for way in ["blocked", "impatient"] {
            scope.spawn(move || check(way));
        }
    });
}

/// Two copies of ggml in one process are not supported.
#[test]
#[ignore = "needs root and the engine"]
fn root_run_reports_an_unsupported_engine() {
    let dir = test_dir("run_two_copies");
    let source = r#"
        #include <dlfcn.h>
        #include <unistd.h>
        int main(int count, char ** files) {
            while (--count) if (!dlopen(files[count], RTLD_NOW)) return 1;
            return pause();
        }
    "#;
    fs::write(dir.join("two.c"), source).unwrap();
    let built = Command::new("cc")
        .args(["-o", "two", "two.c"])
        .current_dir(&dir)
        .status();
    assert!(built.unwrap().success());
    let (engine, ..) = server_command().unwrap();
    let library = engine.with_file_name("libggml-base.so");
    let copy = dir.join("libggml-copy.so");
    fs::copy(&library, &copy).unwrap();
    let libraries = [&library, &copy].map(|path| path.to_str().unwrap());
    let mut command = vec![PROGRAM, "run", "./two"];
    command.extend(libraries);
    let terminal = Terminal::start(&dir, &command);
    terminal.wait_for_text(": it has loaded ggml 2 times, which is not supported.");
    terminal.signal("INT");
    assert_eq!(terminal.wait_for_exit().status, "130");
}
