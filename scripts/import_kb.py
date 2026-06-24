"""Bulk-import an existing folder of .md files into the OSS-backed Wiki.

Usage:
    python scripts/import_kb.py "P:/新建文件夹/aws"
    python scripts/import_kb.py "P:/新建文件夹/aws" --exclude 原始转录 草稿

Walks the folder recursively, imports every .md as a Wiki source page
(no LLM, no summarization — content as-is), updates index.md, and syncs
each file + the index to OSS. A single log line records the batch.

--exclude skips any file whose path contains one of the given folder/name
fragments (matched case-insensitively against path parts). Use it to drop
raw transcripts / drafts and keep only refined notes.

Re-running is idempotent-ish: same-title files produce the same date-slug
filename and overwrite (effectively an update). New titles add new pages.
"""
import argparse
import asyncio
import sys
from pathlib import Path

# allow `from agents...` imports when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _is_excluded(path: Path, excludes: list) -> bool:
    if not excludes:
        return False
    parts = {p.lower() for p in path.parts}
    return any(ex.lower() in parts for ex in excludes)


async def main():
    parser = argparse.ArgumentParser(description="批量导入 .md 到 OSS Wiki")
    parser.add_argument("folder", help="要导入的文件夹路径")
    parser.add_argument("--exclude", nargs="*", default=[],
                        help="跳过路径中包含这些片段的文件（如：原始转录 草稿）")
    args = parser.parse_args()

    src = Path(args.folder)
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

    all_files = sorted(src.rglob("*.md"))
    files = [f for f in all_files if not _is_excluded(f, args.exclude)]
    skipped = len(all_files) - len(files)
    print(f"发现 {len(all_files)} 个 .md 文件" +
          (f"，排除 {skipped} 个（--exclude {args.exclude}）" if skipped else "") +
          f"，实际导入 {len(files)} 个。")
    if not files:
        print("没有可导入的文件。")
        return

    n = 0
    for f in files:
        try:
            content = f.read_text(encoding="utf-8", errors="replace")
            title = f.stem  # fallback; import_page also tries frontmatter/heading
            wiki.import_page(content, title=title, source=f"导入: {f.name}")
            n += 1
            if n % 20 == 0:
                print(f"  已导入 {n}/{len(files)}...")
        except Exception as e:
            print(f"  跳过 {f}: {e}")
    wiki.append_log("import", f"批量导入 {n}/{len(files)} 个文件 from {src}" +
                    (f" (排除 {skipped})" if skipped else ""))
    print(f"\n完成：导入 {n}/{len(files)} 个文件到 Wiki/sources/，已同步 OSS。")
    print(f"index.md / log.md 已更新。可用「检查一下知识库健康」验证。")


if __name__ == "__main__":
    asyncio.run(main())
