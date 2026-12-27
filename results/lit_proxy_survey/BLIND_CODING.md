# Blind re-read (2026-12-28)
Judge only features that enter the FINAL reported SOH model. Read methods + results; never code from memory. Text says nothing -> unclear.
- S1 same-cycle charge capacity (charged Ah / Coulomb count over a full or near-full charge), or segment capacity equal to it up to a constant
- S2 capacity-equivalent discharge input: full (near-full) discharge curve with its length/end point preserved, discharge capacity, or time/capacity to the discharge cut-off at constant current. A window ending well above cut-off is NOT S2; give its limits.
- S2w weak: only a summary statistic / peak / entropy / resampled-to-fixed-length full curve
- S3 full constant-current charging time or energy from the discharged state (partial voltage window = no)
- S4 future information: normalisation or features using a cell's whole life including test cycles, end-of-life cycle, life fraction, stage labels derived from the test cell's own full life
Answers: yes / no / unclear; explicit = stated in text, interpretation = inferred.
CSV columns: paper,S1,S2,S2w,S3,S4,explicit_or_interpretation,final_inputs,quote(<=15 words, exact),location,note
