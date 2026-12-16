//! File handling shared by the desktop and calibration command.
use anyhow::{Context, Result, bail};
use gyro_reframe::calibration::{CalibrationSession, FitResult};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

pub fn load_session(path: &Path) -> Result<CalibrationSession> {
    const LIMIT: u64 = 16 * 1024 * 1024;
    let file = fs::File::open(path).context("실측 세션을 열 수 없습니다")?;
    if file.metadata()?.len() > LIMIT {
        bail!("실측 세션은 16 MiB 이하여야 합니다");
    }
    let mut bytes = Vec::new();
    file.take(LIMIT + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > LIMIT {
        bail!("실측 세션은 16 MiB 이하여야 합니다");
    }
    serde_json::from_slice(&bytes).context("실측 세션 JSON 형식을 확인해 주세요")
}

fn destination(path: &Path) -> Result<PathBuf> {
    if !path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("json"))
    {
        bail!("Calibration output must have a .json extension");
    }
    let parent = fs::canonicalize(
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?;
    let target = parent.join(path.file_name().context("Missing output filename")?);
    if target.try_exists()? {
        bail!("Output already exists: {}", target.display());
    }
    Ok(target)
}

/// Publish both JSON files without replacing existing files, including the input.
pub fn save_result(result: &FitResult, profile: &Path, report: &Path) -> Result<()> {
    let profile = destination(profile)?;
    let report = destination(report)?;
    if profile == report
        || (cfg!(windows)
            && profile
                .to_string_lossy()
                .eq_ignore_ascii_case(&report.to_string_lossy()))
    {
        bail!("Profile and report must have different paths");
    }
    let payloads = [
        (profile, serde_json::to_vec_pretty(&result.calibration)?),
        (report, serde_json::to_vec_pretty(&result.report)?),
    ];
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let mut temporary = Vec::new();
    let mut published = Vec::new();
    let outcome = (|| -> Result<()> {
        for (index, (target, bytes)) in payloads.iter().enumerate() {
            let path = target.parent().unwrap().join(format!(
                ".gyro-fit-{}-{nonce}-{index}.tmp",
                std::process::id()
            ));
            let mut file = fs::OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&path)?;
            temporary.push(path);
            file.write_all(bytes)?;
            file.sync_all()?;
        }
        for ((target, _), source) in payloads.iter().zip(&temporary) {
            // Hard-link creation is atomic and fails if any file already exists.
            fs::hard_link(source, target)
                .with_context(|| format!("Cannot create {}", target.display()))?;
            published.push(target);
        }
        Ok(())
    })();
    if outcome.is_err() {
        for target in published {
            let _ = fs::remove_file(target);
        }
    }
    for path in temporary {
        let _ = fs::remove_file(path);
    }
    outcome
}
