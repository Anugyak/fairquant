# Appendix: RFW dataset access request

RFW (Racial Faces in-the-Wild) is the field-standard benchmark for demographic bias in
face verification -- 6,000 pairs per racial group -- and is what the closest prior work
(Neto et al., BIOSIG 2023) evaluated on. It is not used in this repository's results
because access requires emailed approval from its maintainers, so every result here is
produced on the ungated LFW-derived protocol instead.

This is the access request template, kept here so the path to a second dataset is
documented. Personal details are placeholders.

**To:** wangmei1@bnu.edu.cn
**CC:** (optional) your UNT faculty advisor — a CC'd advisor materially raises response rates
**Subject:** RFW Database Access Request — Anugya Khadka, University of North Texas

> ⚠️ **SEND FROM YOUR UNT ADDRESS (@unt.edu), NOT GMAIL.**
> The stated procedure requires the email of the institution named in the application.
> A gmail.com request is typically ignored.
>
> ⚠️ Fill in the two bracketed fields before sending.

---

Dear Ms. Wang,

I am writing to request access to the Racial Faces in-the-Wild (RFW) database for
non-commercial academic research.

As required, my details are below:

- **Name:** Anugya Khadka
- **Affiliation:** University of North Texas, Dallas, Texas, USA
- **Department:** [YOUR DEPARTMENT — e.g. Department of Computer Science and Engineering]
- **Position:** M.S. student in Artificial Intelligence (graduating May 2026)
- **Email:** [YOUR UNT EMAIL — must be the institutional address]

**Intended use.** I am conducting a study on how post-training quantization affects demographic
fairness in face verification. Specifically, I am investigating whether the demographic
composition of the PTQ calibration set causally influences per-subgroup accuracy degradation —
a question motivated by Neto et al., "Compressed Models Decompress Race Biases" (BIOSIG 2023),
which evaluated on RFW and reported that synthetic calibration data reduces racial bias without
establishing a mechanism. RFW's four-group verification protocol is the standard benchmark in
this area and would make my results directly comparable to that work.

I will use RFW strictly for evaluation in non-commercial academic research, will not reproduce
or redistribute the database or any part of it, and will cite the associated publications in any
resulting work. I agree to the terms of the RFW license agreement.

I would be grateful for the password needed to access the files. Please let me know if any
further information or a signed agreement form would be helpful.

Thank you for making this resource available to the research community.

Best regards,
Anugya Khadka
M.S. Artificial Intelligence, University of North Texas
[YOUR UNT EMAIL]

---

## Notes
- Also consider requesting **BUPT-Balancedface** (same group, same site) — useful if the project
  later extends to quantization-aware training. Separate license agreement.
- The RFW site (whdeng.cn) was **unreachable** from this machine on 22 Nov 2026 (ECONNREFUSED).
  Email may still work. If no reply in ~2 weeks, send a polite follow-up; if still nothing,
  proceed on the Tier-B ungated path — **the project does not depend on this**.
- Record the send date here: **sent on ____________**
