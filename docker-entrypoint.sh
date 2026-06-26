#!/bin/sh
# 容器入口脚本:以 root 启动 → 修正挂载目录属主 → 降到 appuser 运行应用。
#
# 为什么需要:docker-compose 把宿主机 ./data 和 ./vault 挂载进容器,
# 这些目录保留宿主机属主(通常是 root)。容器内应用以 appuser(UID 1000)
# 运行,默认写不进去 → SQLite 报 "attempt to write a readonly database"。
# 本脚本在启动时把挂载目录 chown 给 appuser,再用 gosu 降权执行 CMD。
set -e

APP_USER=appuser
APP_UID=1000
APP_GID=1000

# 确保挂载目录存在(首次启动宿主机可能没创建)
for dir in /app/data /app/vault; do
  [ -d "$dir" ] || mkdir -p "$dir"
  # 只在属主不是 appuser 时才 chown,避免每次启动都对整个 vault 做递归 chown(vault 大了会慢)
  owner=$(stat -c %u "$dir" 2>/dev/null || echo 0)
  if [ "$owner" != "$APP_UID" ]; then
    echo "[entrypoint] chown -R $APP_UID:$APP_GID $dir"
    chown -R "$APP_UID:$APP_GID" "$dir"
  fi
done

# 降到 appuser 执行 CMD(tini 已是 PID 1,这里 exec 接管进程)
exec gosu "$APP_USER:$APP_GID" "$@"
