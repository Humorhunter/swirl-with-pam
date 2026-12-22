# Windows / Mac SSH 代理依赖排查

2026-09-22，只读排查；未修改 shell/VS Code 配置，未中断 SSH、代理或下载任务。尚未获得 Windows/Mac 客户端 SSH 配置，不能宣称两端网络问题已经修复。

## 服务器侧已确认

| 项目 | 证据 |
|---|---|
| 主机 | cluster43，用户 wanghao26 |
| 默认代理 | `.bashrc` 119–122 行将 HTTP_PROXY/HTTPS_PROXY 及小写变量固定到 `http://127.0.0.1:43187` |
| 远端 Codex | 两个已运行的 Codex 进程均继承上述代理地址 |
| 代理监听 | `127.0.0.1:43187` / `[::1]:43187` 属于用户的 `session-135157.scope` |
| 会话归属 | loginctl：Service=sshd，Leader=3241229，2026-09-22 08:13:18 UTC 建立；会话内含 sshd、bash、VS Code 进程 |
| 当前代理连通性 | 经 43187 访问 `https://api.openai.com/v1/models` 得到 HTTP 401；未带 API 凭据，这是网络可达证据，不是账号鉴权成功 |
| 当前直连 | 同一地址在禁用所有环境代理的单次测试中连接失败（5 秒）；不据此声称永久无法直连 |
| 下载任务 | 权重下载 PID 3290365 存在连接 43187 的 socket，同样依赖这个代理出口 |

同一会话内的用户进程和 SSH 来源均已检查；来源地址经过网关，服务器不能仅靠地址区分客户端是 Windows 还是 Mac。监听进程的具体 fd 受权限限制未直接读取。现有证据强烈支持 SSH 反向转发依赖，仍需客户端 `RemoteForward` 或 `ssh -R` 配置确认具体目标。

结合用户“Mac 连接后 Windows 才能联网”的描述，最可能的连接路径为：远端 Codex → cluster43:43187 → Mac 建立的 SSH 转发 → Mac 本地代理。Windows 自己能建立 Remote SSH 并不代表它建立了这一代理出口。

## 待核实的客户端信息

1. Windows 是 SSH 本身无法连接，还是 SSH 能连接但远端 Codex 无法联网。
2. Windows 本地 HTTP/mixed 代理的实际端口与代理软件。
3. Windows/Mac 对应 Host 配置的 RemoteForward/LocalForward/ProxyCommand 行；不要提供私钥、口令、token。

## 不影响现有隧道的 Windows 验证方案

先使用另一个远端回环端口 43188（检查时未监听）。以下 **7890 是示例**，必须替换成 Windows 实际 HTTP/mixed 代理端口；`SSH_ALIAS` 替换成 Windows 现有、能连接的 SSH 别名，保留其跳板机/端口设置。

在 Windows PowerShell 中保持此命令运行：

```powershell
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -R 127.0.0.1:43188:127.0.0.1:7890 SSH_ALIAS
```

此处右侧 127.0.0.1:7890 指 Windows 本机代理，左侧 127.0.0.1:43188 是服务器入口。这个配置语法已通过当前 OpenSSH 的 `ssh -G` 离线解析检查，尚未在 Windows 实际运行。

在服务器另一个终端中验证新入口：

```bash
curl --proxy http://127.0.0.1:43188 --connect-timeout 5 --max-time 15 -s -o /dev/null -w '%{http_code}\n' https://api.openai.com/v1/models
```

返回 401 说明该请求已到达 API；407 是代理认证问题，000 需进一步看连接/TLS 错误。若 Windows 代理本身要求认证，应沿用其认证方案，不在共享文档或命令历史中放密码。

只有新入口确认可用后，再决定将远端 Codex 的代理配置改到该入口，并重新启动对应远端扩展进程以继承环境。仅在终端 export 不会更新已运行的 Codex。现有 43187 不应在验证前删除，也不应让 Mac 与 Windows 同时争用它。

## 后台任务的边界

独立后台会话保证 SSH 断开后进程存活，但不能保证代理隧道断开后仍能联网。此前“SSH 断开不影响下载”的表述缺少这一前提。若希望笔记本全部断开仍继续下载，需使用服务器自身可持续访问的网络出口或独立运行的代理。

OpenAI 关于 SSH 远程项目的说明：命令在远端主机执行；本案的实际执行位置及代理环境以上述本地检查为准。[官方远程连接文档](https://learn.chatgpt.com/docs/remote-connections)。
