"""Bulk-import an existing folder of .md files into the OSS-backed Wiki.

Usage:
    python scripts/import_kb.py "P:/新建文件夹/aws"

Walks the folder recursively, imports every .md as a Wiki source page
(no LLM, no summarization — content as-is), updates index.md, and syncs
each file + the index to OSS. A single log line records the batch.

Re-running is idempotent-ish: same-title files produce the same date-slug
filename and overwrite (effectively an update). New titles add new pages.
"""
import asyncio
import sys
from pathlib import Path

# allow `from agents...` imports when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


async def main():
    if len(sys.argv) < 2:
        print("用法: python scripts/import_kb.py <文件夹路径>")
        sys.exit(1)
    src = Path(sys.argv[1])
    if not src.exists():
        print(f"路径不存在: {src}")
        sys.exit(1)

    from config import get_settings
    from services.oss_client import OSSClient
    from agents.wiki.manager import WikiManager

    s = get_settings()
    oss = OSSClient.from_settings(s)
    wiki = WikiManager(s.obsidian_vault_path, oss=oss,
                       knowledge_folder=s.obsidian_knowledge_folder,
                       wiki_subfolder=s.wiki_subfolder, oss_prefix=s.oss_wiki_prefix)
    wiki.ensure_layout()

    files = sorted(src.rglob("*.md"))
    print(f"发现 {len(files)} 个 .md 文件，开始导入...")
    n = 0
    for f in files:
        try:
            content = f.read_text(encoding="utf-8", errors="replace")
            title = f.stem  # fallback; import_page also tries frontmatter/heading
            fname = wiki.import_page(content, title=title, source=f"导入: {f.name}")
            n += 1
            if n % 20 == 0:
                print(f"  已导入 {n}/{len(files)}...")
        except Exception as e:
            print(f"  跳过 {f}: {e}")
    wiki.append_log("import", f"批量导入 {n}/{len(files)} 个文件 from {src}")
    print(f"\n完成：导入 {n}/{len(files)} 个文件到 Wiki/sources/，已同步 OSS。")
    print(f"index.md / log.md 已更新。可用「检查一下知识库健康」验证。")


if __name__ == "__main__":
    asyncio.run(main())
