# -*- coding: utf-8 -*-
"""25份报告清单（A任务1 定稿，v1）。

来源：B交付 data/manifest_candidates_v1.csv（293行候选池）。
筛选口径（与选题报告/技术文档一致）：
  1. 协定领域限 ADA / SCM / SA（含 ADA|SCM 双领域）；
  2. 文书类型限 PANEL / AB 报告，英文官方版；
  3. 排除 SCM 补贴项目争端（measure_type 为空，如 Brazil-Aircraft、
     Canada-Aircraft、Airbus 类），它们不是贸易救济措施争端；
  4. 排除共用联合报告的重复计数（本清单未选 US-Steel Safeguards 联合报告组）；
  5. 纳入立题预实验的 DS344(PANEL+AB)、DS350(PANEL)、DS523(PANEL)；
     DS523 报告 2018-12-18 散发但未获通过，note 注明；
  6. 覆盖 doc_type × agreement_area 全部 8 个分层格子，年份 2000-2018。

doc_id 年份采用候选池口径（通过日期年份；DS523 用散发年份）。
"""

SELECTED = [
    # ---- ADA（9 份）----
    "DS344_PANEL_2008",  # 预实验报告：US - Stainless Steel (Mexico)
    "DS344_AB_2008",     # 预实验报告（接口示例同案）
    "DS350_PANEL_2009",  # 预实验报告：US - Continued Zeroing (EC)，DISTINGUISH 密集
    "DS141_AB_2001",     # EC - Bed Linen（零归零方法经典先例）
    "DS184_AB_2001",     # US - Hot-Rolled Steel (Japan)
    "DS397_AB_2011",     # EC - Fasteners (China)
    "DS397_PANEL_2011",  # 同案专家组报告（与 AB 成对）
    "DS471_AB_2017",     # US - Anti-Dumping Methodologies (China)
    "DS471_PANEL_2017",  # 同案专家组报告（与 AB 成对）
    # ---- SCM（7 份）----
    "DS212_PANEL_2003",  # US - Countervailing Measures on Certain EC Products
    "DS336_AB_2007",     # Japan - DRAMs (Korea)
    "DS336_PANEL_2007",  # 同案专家组报告（与 AB 成对）
    "DS437_AB_2015",     # US - Countervailing Measures (China)，公共机构先例
    "DS437_PANEL_2015",  # 同案专家组报告（与 AB 成对）
    "DS523_PANEL_2018",  # 预实验报告：US - Pipes and Tubes (Turkey)，已散发未通过
    "DS213_PANEL_2002",  # US - Carbon Steel
    # ---- SA（6 份）----
    "DS121_AB_2000",     # Argentina - Footwear (EC)
    "DS98_AB_2000",      # Korea - Dairy
    "DS202_AB_2002",     # US - Line Pipe (Korea)
    "DS166_AB_2001",     # US - Wheat Gluten
    "DS468_PANEL_2015",  # Ukraine - Passenger Cars (Japan)
    "DS546_PANEL_2023",  # US - Safeguard Measure on Washers（近年保障措施）
    # ---- ADA|SCM（3 份）----
    "DS379_AB_2011",     # US - AD/CVD Duties (China)
    "DS449_PANEL_2014",  # US - CVD and AD Measures (China)
    "DS464_PANEL_2016",  # US - Washing Machines (Korea)
]

# 替换记录：第一版清单里 wto.org 无公开 PDF 的 7 份（DS219/DS312/DS296/DS299/
# DS257/DS490/DS496，两套命名均 404），按同分层格子的原则换成同案成对报告，
# See the project README for data sources and usage.

# 排除项记录（included=false，写进 manifest.csv 备查；校验口径见 README）
EXCLUDED = [
    ("DS46_AB_1999", "excluded:SCM补贴项目争端(巴西-航空器,PROEX出口补贴,非贸易救济措施争端)"),
    ("DS108_AB_2002", "excluded:SCM补贴项目争端(美国-外国销售公司,FSC税收补贴,非贸易救济措施争端)"),
    ("DS316_AB_2011", "excluded:SCM补贴项目争端(欧盟-大型民用航空器,补贴项目争端)"),
    ("DS162_AB_2000", "excluded:联合报告重复计数(美国-1916年法,DS136/DS162共用报告,取DS136不重复计)"),
]
