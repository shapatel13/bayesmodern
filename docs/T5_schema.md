# T5: SDBench schema probe (key paths, types, counts; no values)

Records: 488

## Top-level keys

| key | records | types |
|---|---|---|
| case_id | 488 | {'int': 488} |
| mimic_note_id | 488 | {'str': 488} |
| case_title | 488 | {'str': 488} |
| final_diagnosis | 488 | {'str': 488} |
| case_summary | 488 | {'str': 488} |
| full_text | 488 | {'str': 488} |
| estimated_clinician_visits | 488 | {'int': 488} |
| tests | 488 | {'list': 488} |
| case_sets | 488 | {'list': 488} |

## `tests[]` item keys

| key | items |
|---|---|
| name | 6985 |

## `case_sets` values

| split | records |
|---|---|
| validation | 254 |
| train | 163 |
| test | 71 |

## Discharge-summary sections found by the gatekeeper parser (records; n >= 30)

| section | records |
|---|---|
| Case Summary | 488 |
| Name | 488 |
| Admission Date | 488 |
| Date of Birth | 488 |
| Service | 488 |
| Allergies | 488 |
| Attending | 488 |
| Major Surgical or Invasive Procedure | 488 |
| Discharge Condition | 488 |
| Pertinent Results | 486 |
| Discharge Instructions | 482 |
| History of Present Illness | 480 |
| Past Medical History | 479 |
| Followup Instructions | 479 |
| Chief Complaint | 477 |
| Discharge Medications | 477 |
| Family History | 475 |
| Discharge Disposition | 475 |
| Social History | 474 |
| Discharge Diagnosis | 469 |
| Physical Exam | 468 |
| Medications on Admission | 455 |
| Brief Hospital Course | 431 |
| Facility | 222 |

## Report sub-headers inside Pertinent Results (records; n >= 30)

Headers the gatekeeper strips from imaging/procedure reports (they reveal the ordering clinician's suspicion): ['CLINICAL HISTORY', 'CLINICAL INFORMATION', 'HISTORY', 'INDICATION', 'REASON', 'REASON FOR EXAM', 'REASON FOR EXAMINATION'].

| header | records |
|---|---|
| IMPRESSION | 226 |
| ADMISSION LABS | 98 |
| DISCHARGE LABS | 85 |
| IMAGING | 69 |
| FINDINGS | 68 |
