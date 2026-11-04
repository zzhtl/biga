use super::types::Task;
use std::{process::Stdio, time::Duration};
use tokio::{io::{AsyncRead, AsyncReadExt, AsyncWriteExt}, process::Command, sync::watch};

pub struct Outcome {
    pub status: &'static str,
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub error: Option<String>,
}

async fn capture(mut reader: impl AsyncRead + Unpin) -> Result<String, String> {
    let mut stored = Vec::new();
    let mut buffer = [0; 4096];
    let mut truncated = false;
    loop {
        let count = reader.read(&mut buffer).await.map_err(|e| e.to_string())?;
        if count == 0 { break; }
        let keep = count.min(65536_usize.saturating_sub(stored.len()));
        stored.extend_from_slice(&buffer[..keep]);
        truncated |= keep < count;
    }
    let mut text = String::from_utf8_lossy(&stored).into_owned();
    if truncated { text.push_str("\n[输出超过 64 KiB，后续内容已截断]"); }
    Ok(text)
}

async fn stop_tree(child: &mut tokio::process::Child, pid: Option<u32>) {
    if let Some(pid) = pid {
        #[cfg(unix)]
        { let _ = Command::new("kill").args(["-KILL", "--", &format!("-{pid}")]).stdout(Stdio::null()).stderr(Stdio::null()).status().await; }
        #[cfg(windows)]
        { let _ = Command::new("taskkill").args(["/PID", &pid.to_string(), "/T", "/F"]).stdout(Stdio::null()).stderr(Stdio::null()).status().await; }
    }
    let _ = child.kill().await;
    let _ = child.wait().await;
}

async fn output(handle: &mut tokio::task::JoinHandle<Result<String, String>>) -> Result<String, String> {
    match tokio::time::timeout(Duration::from_secs(3), &mut *handle).await {
        Ok(result) => result.map_err(|e| e.to_string())?,
        Err(_) => {
            handle.abort();
            Err("脚本已退出但输出管道未关闭，请勿在任务中启动独立后台进程".into())
        }
    }
}

pub async fn execute(task: &Task, mut cancel: watch::Receiver<bool>) -> Outcome {
    let mut result = Outcome { status: "failed", exit_code: None, stdout: String::new(), stderr: String::new(), error: None };
    let mut command = Command::new(&task.executable);
    command.args(&task.args).current_dir(&task.working_directory)
        .env("BIGA_TASK_ID", &task.id).env("BIGA_TIMEZONE", "Asia/Shanghai")
        .stdin(if task.input_json.trim().is_empty() { Stdio::null() } else { Stdio::piped() })
        .stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
    #[cfg(unix)]
    command.process_group(0);
    if *cancel.borrow() {
        result.status = "cancelled";
        result.error = Some("任务已取消".into());
        return result;
    }
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(e) => { result.error = Some(format!("无法启动脚本：{e}")); return result; }
    };
    let pid = child.id();
    let mut stdout = tokio::spawn(capture(child.stdout.take().expect("已配置 stdout 管道")));
    let mut stderr = tokio::spawn(capture(child.stderr.take().expect("已配置 stderr 管道")));
    let input = task.input_json.clone();
    let stdin = child.stdin.take();
    let mut writer = tokio::spawn(async move {
        if let Some(mut stdin) = stdin {
            stdin.write_all(input.as_bytes()).await.map_err(|e| e.to_string())?;
            stdin.shutdown().await.map_err(|e| e.to_string())?;
        }
        Ok::<_, String>(String::new())
    });
    tokio::select! {
        status = child.wait() => match status {
            Ok(status) => {
                result.exit_code = status.code();
                result.status = if status.success() { "succeeded" } else { "failed" };
                if !status.success() { result.error = Some(format!("脚本执行失败：{status}")); }
            }
            Err(e) => { result.error = Some(format!("等待脚本失败：{e}")); }
        },
        _ = tokio::time::sleep(Duration::from_secs(task.timeout_seconds as u64)) => {
            result.status = "timed_out";
            result.error = Some(format!("超过 {} 秒，任务已终止", task.timeout_seconds));
        }
        _ = cancel.changed() => {
            result.status = "cancelled";
            result.error = Some("任务被取消或 BigA 正在退出".into());
        }
    }
    // 包括脚本启动的子进程，避免超时/退出后遗留另一个调度器。
    stop_tree(&mut child, pid).await;
    let (out, err, written) = tokio::join!(output(&mut stdout), output(&mut stderr), output(&mut writer));
    result.stdout = out.as_ref().cloned().unwrap_or_default();
    result.stderr = err.as_ref().cloned().unwrap_or_default();
    if result.status == "succeeded" {
        if let Some(error) = out.err().or(err.err()).or(written.err()) {
            result.status = "failed";
            result.error = Some(error);
        }
    }
    result
}
