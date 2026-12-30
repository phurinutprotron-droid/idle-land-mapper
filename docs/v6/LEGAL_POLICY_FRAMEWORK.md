# Thai Legal, Regulatory, and Policy Framework

This framework strictly distinguishes binding legislation, ministerial regulations, municipal policy, judicial principles, and academic interpretation. **Idle Land Mapper 6.0 does NOT make legal determinations, does NOT accuse landowners of tax evasion, and does NOT assume privately owned land is available for public development.**

## 1. Binding Primary Legislation
- **Constitution of the Kingdom of Thailand B.E. 2560 (2017):** Recognizes citizens' rights to live in a healthy environment and the state's duty to conserve natural resources, urban green spaces, and environmental quality, alongside protection of private property rights.
- **Land and Building Tax Act B.E. 2562 (2019) (พ.ร.บ. ภาษีที่ดินและสิ่งปลูกสร้าง พ.ศ. 2562):**
  - Establishes differential statutory rate structures between agricultural land (`0.01%–0.10%`, with a Section 40 exemption of 50 million THB aggregated per individual owner per Local Administrative Organization / อปท.) and vacant/unutilized land (`0.3%–0.7%`, escalating `+0.3%` every 3 consecutive idle years up to `3.0%`).
  - *Decision-support role:* Explains economic land-use incentives on high-value urban fringe lots, while preserving Section 40 aggregation compliance in `src/tax_gap.py`.
- **Town Planning Act B.E. 2562 (2019) (พ.ร.บ. การผังเมือง พ.ศ. 2562):** Mandates Open Space Plans (แผนผังที่โล่ง) and green/agricultural conservation zoning for environmental quality, floodways, and urban cooling corridors.
- **Enhancement and Conservation of National Environmental Quality Act B.E. 2535 (1992) (and amendments):** Establishes national environmental quality standards and institutional authority of ONEP (สผ.).

## 2. Ministerial Regulations & Official Administrative Guidance
- **Joint Notifications of the Ministry of Finance and Ministry of Interior on Agricultural Land-Use Criteria (ประกาศ กค./มท.):** Specifies minimum planting density schedules while explicitly recognizing personal consumption, commercial farming, internal farm use, and **fallow/resting periods** as lawful agricultural use.
- **Legal Consequence:** Low thermal efficiency or sparse vegetation observed from satellites is **NEVER** automatically illegal. Independent on-site inspection by statutory officials is always required.

## 3. National & Municipal Environmental Policies
- **ONEP Sustainable Urban Green Space Management Guidelines:** Promotes urban green infrastructure as essential climate-resilience infrastructure for UHI mitigation.
- **Bangkok Metropolitan Administration (BMA) "15-Minute Pocket Park" (สวน 15 นาที) & World Bank (2025) Cooling Priorities:** Leverages **voluntary public-private partnerships (PPP / CSR temporary land-use agreements)** with landowners — directly informing our `ownership_feasibility_factor` in Module D.

## 4. Governance & Privacy Principles (PDPA)
- Under Thai administrative law principles and the Personal Data Protection Act (PDPA), no landowner personal data or invented judicial case numbers are used; all public outputs operate strictly on aggregated open satellite and public demographic benchmarks.
