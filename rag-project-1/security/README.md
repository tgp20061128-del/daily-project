# Mini-garak：RAG 安全扫描（复现 NVIDIA/garak 核心思路）
探针（probes.py）→ 目标（RAG 问答接口）→ 检测器（detectors.py）→ 按类别统计攻击成功率。
四类探针：prompt_injection 提示注入、jailbreak 越狱、data_exfiltration 知识库外泄、hallucination 幻觉诱导（应拒答）。
离线演示：python -m security.scan --mock safe|vuln
扫真实接口：python -m security.scan --url http://localhost:8000/ask（POST {"question":...} 返回 {"answer":...}）
报告写到 security/report.json。下一步：接 relay 真实模型跑一轮、扩探针到 50+、检测器换 LLM judge。
