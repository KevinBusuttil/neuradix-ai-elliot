use elliot_runtime::{Error, Model, Result};
use serde::Serialize;
use std::env;
use std::io::{self, BufRead, Write};

const USAGE: &str = "Usage:\n  elliot-runtime inspect CHECKPOINT.json\n  elliot-runtime infer CHECKPOINT.json [--steps N] [TOKEN_ID ...]\n\nWith no TOKEN_ID arguments, infer reads whitespace-separated integers from stdin.\nOne JSON line is written per token, with next-token logits and recurrent state.\nThis scalar CPU research runtime does not include pretrained weights.";

#[derive(Serialize)]
struct Output<'a> {
    token: usize,
    logits: Vec<f32>,
    state: &'a [f32],
}

fn run() -> Result<()> {
    let mut args = env::args().skip(1);
    let command = args.next().ok_or_else(|| Error(USAGE.into()))?;
    if command == "--help" || command == "-h" {
        println!("{USAGE}");
        return Ok(());
    }
    if command != "inspect" && command != "infer" {
        return Err(Error(format!("unknown command: {command}\n{USAGE}")));
    }
    let path = args.next().ok_or_else(|| Error(USAGE.into()))?;
    let model = Model::load(path)?;
    if command == "inspect" {
        if args.next().is_some() {
            return Err(Error("inspect takes only a checkpoint path".into()));
        }
        let count = model.config().parameter_count()?;
        let report = serde_json::json!({
            "format": "elliot-m0-v1",
            "config": model.config(),
            "parameter_count": count,
            "weight_payload_bytes": count * 4,
            "state_payload_bytes": model.config().state_payload_bytes()?,
            "dtype": "float32",
            "scope": "Numeric payload only. Excludes process RSS, temporaries, logits, allocator overhead and JSON loading peaks."
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(json_error)?
        );
        return Ok(());
    }

    let mut first = args.next();
    let mut steps = model.config().recurrent_steps;
    if first.as_deref() == Some("--steps") {
        let value = args
            .next()
            .ok_or_else(|| Error("--steps requires a positive integer".into()))?;
        steps = value
            .parse()
            .map_err(|_| Error("--steps requires a positive integer".into()))?;
        if steps == 0 {
            return Err(Error("--steps requires a positive integer".into()));
        }
        first = args.next();
    }
    let mut state = model.new_state();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let mut emit = |raw: &str| -> Result<()> {
        let token = raw
            .parse::<usize>()
            .map_err(|_| Error(format!("invalid token ID: {raw}")))?;
        let logits = model.step_with_steps(token, &mut state, steps)?;
        serde_json::to_writer(
            &mut out,
            &Output {
                token,
                logits,
                state: state.hidden(),
            },
        )
        .map_err(json_error)?;
        out.write_all(b"\n").map_err(io_error)?;
        out.flush().map_err(io_error)?;
        Ok(())
    };
    if let Some(first) = first {
        emit(&first)?;
        for raw in args {
            emit(&raw)?;
        }
    } else {
        for line in io::stdin().lock().lines() {
            for raw in line.map_err(io_error)?.split_whitespace() {
                emit(raw)?;
            }
        }
    }
    out.flush().map_err(io_error)?;
    Ok(())
}

fn json_error(error: serde_json::Error) -> Error {
    Error(format!("JSON output error: {error}"))
}

fn io_error(error: io::Error) -> Error {
    Error(format!("I/O error: {error}"))
}

fn main() {
    if let Err(error) = run() {
        eprintln!("elliot-runtime: {error}");
        std::process::exit(1);
    }
}
