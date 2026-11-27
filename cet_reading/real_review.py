"""Create a local reading packet for manual annotation and blind recommendation review."""
import argparse
from pathlib import Path

from .data import read_json
from .real_data import ROOT, sample


def write_packet(root, pairs_path):
    passages, questions, _ = sample()
    pairs = read_json(pairs_path)["pairs"]
    root.mkdir(parents=True, exist_ok=True)

    def anchor(uid):
        return uid.replace(":", "-")

    articles = [
        "# 真题复核材料",
        "",
        "材料用于本地复核。题库参考答案用于核对，遇到有争议的答案请记录。",
        "",
    ]
    for passage in passages:
        articles.extend([f"## {passage['passage_id']} · {passage['split']}", ""])
        for p in passage["paragraphs"]:
            articles.extend([f"**{p['paragraph_id']}** {p['text']}", ""])
        for q in questions:
            if q["passage_id"] != passage["passage_id"]:
                continue
            key = q["question_id"]
            articles.extend([f'<a id="{anchor(key)}"></a>', f"### {key}", "", q["stem"], ""])
            articles.extend(f"- {letter}. {item}" for letter, item in q["options"].items())
            articles.extend(["", f"参考答案 **{q['reference_answer']}**", ""])
    (root / "真题复核材料.md").write_text("\n".join(articles), encoding="utf-8")

    queue = [
        "# 推荐相关性复核",
        "",
        "点击题号查看原文、题干、选项和参考答案。判断候选是否练习与查询相同的主要阅读技能。",
        "如果两题只共享话题，仍标为不相关。按队列顺序填写对应 JSON 的 relevant 和 rationale。",
        "队列已合并重复候选，按题号排序。评分前可只看此文件和原题，避免看到推荐来源和模型排序。",
        "",
    ]
    last_query = None
    for number, pair in enumerate(pairs, 1):
        key, candidate = pair["query_id"], pair["candidate_id"]
        if key != last_query:
            queue.extend([f"## 查询 [{key}](真题复核材料.md#{anchor(key)})", ""])
            last_query = key
        queue.append(f"- {number}. [{candidate}](真题复核材料.md#{anchor(candidate)})")
    (root / "推荐盲审索引.md").write_text("\n".join(queue) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs_path", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data/private/cet4-review")
    args = parser.parse_args()
    write_packet(args.output, args.pairs_path)
    print(args.output)


if __name__ == "__main__":
    main()

