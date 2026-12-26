#!/usr/bin/env bash
set -euo pipefail
exec python3 - "$(cd "$(dirname "$0")" && pwd)" "$@" <<'PY'
import argparse, hashlib, json, os, subprocess, sys, tarfile
from pathlib import Path, PurePosixPath

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

p=argparse.ArgumentParser(description='安装三小时动作自适应窗口代码（复用完整D9目录）并可选启动5080任务')
p.add_argument('package_dir',type=Path)
p.add_argument('--repo',type=Path)
p.add_argument('--launch',action='store_true')
p.add_argument('--check-only',action='store_true')
a=p.parse_args()
if a.launch and a.check_only:p.error('--launch与--check-only不能同时使用')
archive=a.package_dir/'ral_motion3h_code_20261128.tar.gz'
sidecar=Path(str(archive)+'.sha256')
if not archive.is_file() or not sidecar.is_file():p.error('请将训练tar.gz和.sha256放在安装脚本旁边')
if sha(archive)!=sidecar.read_text().split()[0]:p.error('代码包校验失败，请重新传输')
candidates=[a.repo] if a.repo else [Path.cwd(),Path.home()/'Projects/Supermimic-z01',Path.home()/'projects/Supermimic-z01',Path.home()/'project/Supermimic-z01',Path.home()/'Supermimic-z01']
root=next((x.resolve() for x in candidates if x and (x/'pyproject.toml').is_file() and (x/'tools/ral_cd.py').is_file()),None)
if root is None:p.error('找不到现有仓库。请加 --repo /真实路径/Supermimic-z01；不要新建空目录代替仓库')
with tarfile.open(archive) as tar:
    members=tar.getmembers();names=[m.name for m in members]
    if len(names)!=len(set(names)) or sum(m.size for m in members)>512*1024**2:p.error('训练包重复或过大')
    if any(not m.isfile() or PurePosixPath(m.name).is_absolute() or '..' in PurePosixPath(m.name).parts for m in members):p.error('代码包包含不安全路径')
    manifest=json.load(tar.extractfile('motion3h_package_manifest.json'))
    if set(names)!=set(manifest['files'])|{'motion3h_package_manifest.json'}:p.error('代码包清单不符')
    payload={name:tar.extractfile(name).read() for name in manifest['files']}
for name,raw in payload.items():
    if hashlib.sha256(raw).hexdigest()!=manifest['files'][name]:p.error('文件校验失败：'+name)
    dst=root/name
    if dst.is_symlink() or root not in dst.resolve().parents:p.error('目标路径不可写入：'+str(dst))
    if dst.exists() and (not dst.is_file() or sha(dst)!=manifest['files'][name]):p.error('现有同名文件不同，未覆盖：'+str(dst))
config=json.loads(payload['configs/ral/motion_three_hour_v1.json'])
for name,expected in config['required_existing_files_sha256'].items():
    if not (root/name).is_file() or sha(root/name)!=expected:p.error('D9基础代码不匹配：'+name+'。请保留旧结果并先核实仓库版本')
print('仓库：',root,flush=True)
print('代码包与基础依赖文件校验通过。',flush=True)
if a.check_only:sys.exit(0)
for name,raw in payload.items():
    dst=root/name
    if not dst.exists():
        dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(raw)
    if name.endswith('.sh'):dst.chmod(dst.stat().st_mode|0o111)
python=root/'.venv/bin/python'
if not python.is_file():p.error('现有仓库缺少.venv，请先按README配置uv环境')
subprocess.run(['bash','scripts/ral_5080_motion3h.sh','--check-inputs'],cwd=root,check=True)
if a.launch:
    gpu=subprocess.check_output([str(python),'-c','import torch; print(torch.cuda.get_device_name())'],cwd=root,env=os.environ|{'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES','0')},text=True).strip()
    if '5080' not in gpu:p.error('本启动器仅启动5080，实际GPU：'+gpu)
    status=root/'logs/ral_motion3h/motion3h01_5080/status.json'
    console=root/'logs/motion3h01_5080_console.log'
    if status.parent.exists() or console.exists():p.error('motion3h01_5080已有记录，拒绝重复启动；请按说明查看状态或续跑')
    console.parent.mkdir(parents=True,exist_ok=True)
    with console.open('xb') as stream:
        proc=subprocess.Popen(['bash','scripts/ral_5080_motion3h.sh','--session','motion3h01'],cwd=root,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    print('已提交后台进程PID：',proc.pid,flush=True)
    print('主日志：',console,flush=True)
    print('状态文件（预检查完成后生成）：',status,flush=True)
    print('请查看日志确认任务开始；提交进程不等于模型已经训练完成。',flush=True)
else:
    print('安装与输入检查完成。启动命令见 docs/ral_motion3h_20261128.txt',flush=True)
PY

