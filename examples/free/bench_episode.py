"""Free-track benchmark with an ENVIRONMENT (multi-turn, tool calls): the shape an N20 harness plugs into.

    python steps/3_compare.py --adapter <adapter> --bench examples/free/bench_episode.py --regress none

The lab calls load() once, then episode(chat, item) k times per item for base and adapted.
chat(messages, tools=None) sends one request and returns a Reply (.text, .tool_calls, token counts);
the lab adds the token counts to "tokens / solved". Return True/False or a score in [0, 1].
This toy: a currency tool. PASS = the model called convert() with the right arguments AND its final
answer contains the converted amount. Rates are made up.
"""
RATES = {("USD", "VND"): 25_000, ("EUR", "VND"): 27_000, ("JPY", "VND"): 170, ("VND", "USD"): 1 / 25_000}
TOOLS = [{"type": "function", "function": {
    "name": "convert", "description": "Đổi tiền theo tỷ giá nội bộ (tỷ giá giả lập).",
    "parameters": {"type": "object", "properties": {
        "amount": {"type": "number"}, "src": {"type": "string"}, "dst": {"type": "string"}},
        "required": ["amount", "src", "dst"]}}}]
SYSTEM = "Bạn là trợ lý tài chính. Luôn dùng tool convert để đổi tiền, rồi trả lời ngắn kèm con số."


def load():
    cases = [(120, "USD", "VND"), (35, "EUR", "VND"), (9000, "JPY", "VND"), (2_500_000, "VND", "USD"),
             (7, "USD", "VND"), (480, "EUR", "VND")]
    return [{"id": f"fx-{i}", "amount": a, "src": s, "dst": d, "messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Đổi giúp mình {a:,} {s} sang {d}."}]} for i, (a, s, d) in enumerate(cases)]


def episode(chat, item):
    msgs = list(item["messages"])
    want = item["amount"] * RATES[(item["src"], item["dst"])]
    called_right = False
    for _ in range(3):
        r = chat(msgs, tools=TOOLS)
        if not r.tool_calls:
            digits = "".join(ch for ch in r.text if ch.isdigit() or ch == ".")
            return called_right and any(str(round(want, x)).replace(".0", "") in digits.replace(",", "") for x in (0, 2))
        c = r.tool_calls[0]
        a = c["arguments"]
        ok = c["name"] == "convert" and abs(float(a.get("amount", -1)) - item["amount"]) < 1e-6 \
            and a.get("src") == item["src"] and a.get("dst") == item["dst"]
        called_right = called_right or ok
        result = round(float(a.get("amount", 0)) * RATES.get((a.get("src"), a.get("dst")), 0), 2) if ok else "lỗi tham số"
        msgs += [{"role": "assistant", "content": r.text or "", "tool_calls": [{"type": "function", "function": c}]},
                 {"role": "tool", "name": "convert", "content": str(result)}]
    return False
