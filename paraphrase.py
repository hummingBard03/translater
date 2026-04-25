#!/usr/bin/env python3
"""言い換えバリエーター - 同じ文を5つの文体に一括変換"""

import sys
import argparse
import anthropic
from dotenv import load_dotenv

load_dotenv()


SYSTEM_PROMPT = """あなたは日本語の文章を異なる文体に変換する専門家です。

与えられた文章を以下の5つの文体で書き直してください。原文の意味・内容を保ちつつ、各文体の特徴を最大限に活かしてください。

文体の定義：
- colloquial（口語体）: 日常会話のようなくだけた話し言葉。「〜じゃん」「〜だよね」「〜って感じ」など。
- formal（硬め）: フォーマルで格式のある書き言葉。「〜でございます」「〜においては」「〜の次第です」など。
- emotional（エモい）: 感情豊かで共感を呼ぶ表現。感嘆符や感情的な言葉を多用し、読者の心に直接訴える。
- academic（学術的）: 論文・学術文書のような客観的・分析的な表現。「〜と考えられる」「〜という観点から」など。
- sns（SNS向け）: ツイートやInstagramに適した短くキャッチーな表現。絵文字・改行・ハッシュタグを効果的に使う。"""

OUTPUT_TOOL = {
    "name": "output_variations",
    "description": "5つの文体変換結果を構造化して出力する",
    "input_schema": {
        "type": "object",
        "properties": {
            "colloquial": {"type": "string", "description": "口語体: カジュアルな話し言葉"},
            "formal":     {"type": "string", "description": "硬め: フォーマルな書き言葉"},
            "emotional":  {"type": "string", "description": "エモい: 感情豊かな表現"},
            "academic":   {"type": "string", "description": "学術的: 論文スタイルの表現"},
            "sns":        {"type": "string", "description": "SNS向け: ソーシャルメディア向け短文"},
        },
        "required": ["colloquial", "formal", "emotional", "academic", "sns"],
    },
}

LABELS = {
    "colloquial": ("🗣️ ", "口語体"),
    "formal":     ("📋 ", "硬め"),
    "emotional":  ("💖 ", "エモい"),
    "academic":   ("🎓 ", "学術的"),
    "sns":        ("📱 ", "SNS向け"),
}


def convert(text: str, model: str = "claude-opus-4-7") -> dict:
    client = anthropic.Anthropic()
    # system prompt にキャッシュを設定（繰り返し呼び出し時にコスト削減）
    response = client.messages.create(
        model=model,
        max_tokens=2048,
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": text}],
        tools=[OUTPUT_TOOL],
        tool_choice={"type": "tool", "name": "output_variations"},
    )
    tool_block = next((b for b in response.content if b.type == "tool_use"), None)
    if tool_block is None:
        raise ValueError("ツール呼び出しブロックが見つかりません")
    return tool_block.input


def display(original: str, variations: dict) -> None:
    sep = "─" * 55
    print(f"\n原文: {original}")
    print(sep)
    for field, (icon, label) in LABELS.items():
        value = variations.get(field, "")
        print(f"\n{icon}{label}")
        print(f"  {value}")
    print(f"\n{sep}")


def main():
    parser = argparse.ArgumentParser(
        description="日本語文章を5つの文体（口語・硬め・エモい・学術的・SNS向け）に変換",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用例:
  python paraphrase.py "今日は天気がいいですね。"
  echo "明日の会議に出席できません。" | python paraphrase.py
  python paraphrase.py --model claude-sonnet-4-6 "勉強が大切だと思う。"
        """,
    )
    parser.add_argument("text", nargs="?", help="変換する文章（省略時は標準入力）")
    parser.add_argument("--model", default="claude-opus-4-7", help="Claudeモデル名")
    args = parser.parse_args()

    if args.text:
        text = args.text.strip()
    elif not sys.stdin.isatty():
        text = sys.stdin.read().strip()
    else:
        parser.print_help()
        sys.exit(0)

    if not text:
        print("エラー: テキストが空です", file=sys.stderr)
        sys.exit(1)

    print("変換中...", end="", flush=True, file=sys.stderr)
    try:
        variations = convert(text, args.model)
    except Exception as e:
        print(f"\nエラー: {e}", file=sys.stderr)
        sys.exit(1)
    print(" 完了\n", file=sys.stderr)

    display(text, variations)


if __name__ == "__main__":
    main()
