# Map check: the 12-05 lines against Ofir's glass (2026-12-09)

Rules unchanged: rules.json sha256 1f0c3f8b312231860ab5f95167c3ef405a54513423976914f08b278bdb2228ad; RULES_AMENDMENT_1.md sha256 64b52bbf50b1efdc81733a3f05e3a9aa499b762b36d9aebd2d8e9ddc7263a5a8.
Test S as on 12-05: a pass needs a gain of at least 0.10 in at least 6 of the 8 models. Walls and glass both block, so only glass drawn where nothing was drawn before can change a distance.

| Score | Area | Models reaching the margin, 12-05 | Now | Shading, 12-05 | Now |
|---|---|---|---|---|---|
| PA | Yaakov garden | 8 of 8 | 8 of 8 | yes | yes |
| PA | Louis hall, ground floor | 8 of 8 | 8 of 8 | yes | yes |
| PA | Second floor | 8 of 8 | 8 of 8 | yes | yes |
| NA | Yaakov garden | 6 of 8 | 6 of 8 | yes | yes |
| NA | Louis hall, ground floor | 5 of 8 | 5 of 8 | no | no |
| NA | Second floor | 2 of 8 | 2 of 8 | no | no |

Gains by model (12-05 -> now; * = reaches the margin of 0.10):

- PA, Yaakov garden: GPT-5.4 +0.327* -> +0.332*; GPT Sol +0.278* -> +0.282*; Gemini 3.1 +0.223* -> +0.226*; Gemini Carbon +0.270* -> +0.275*; Qwen3.5 +0.257* -> +0.261*; Qwen3.8 +0.123* -> +0.124*; Kimi K2.6 +0.222* -> +0.223*; Kimi K3.1 +0.261* -> +0.265*; consensus +0.321* -> +0.325*
- PA, Louis hall, ground floor: GPT-5.4 +0.235* -> +0.235*; GPT Sol +0.264* -> +0.264*; Gemini 3.1 +0.218* -> +0.218*; Gemini Carbon +0.202* -> +0.202*; Qwen3.5 +0.189* -> +0.189*; Qwen3.8 +0.258* -> +0.258*; Kimi K2.6 +0.170* -> +0.170*; Kimi K3.1 +0.146* -> +0.146*; consensus +0.232* -> +0.232*
- PA, Second floor: GPT-5.4 +0.292* -> +0.292*; GPT Sol +0.256* -> +0.256*; Gemini 3.1 +0.279* -> +0.279*; Gemini Carbon +0.281* -> +0.281*; Qwen3.5 +0.174* -> +0.174*; Qwen3.8 +0.226* -> +0.226*; Kimi K2.6 +0.267* -> +0.267*; Kimi K3.1 +0.287* -> +0.287*; consensus +0.293* -> +0.293*
- NA, Yaakov garden: GPT-5.4 +0.117* -> +0.118*; GPT Sol +0.222* -> +0.225*; Gemini 3.1 +0.096 -> +0.098; Gemini Carbon +0.125* -> +0.129*; Qwen3.5 +0.148* -> +0.147*; Qwen3.8 +0.104* -> +0.103*; Kimi K2.6 +0.025 -> +0.025; Kimi K3.1 +0.152* -> +0.150*; consensus +0.144* -> +0.145*
- NA, Louis hall, ground floor: GPT-5.4 +0.183* -> +0.183*; GPT Sol +0.241* -> +0.241*; Gemini 3.1 +0.036 -> +0.036; Gemini Carbon +0.271* -> +0.271*; Qwen3.5 +0.022 -> +0.022; Qwen3.8 +0.019 -> +0.019; Kimi K2.6 +0.152* -> +0.152*; Kimi K3.1 +0.193* -> +0.193*; consensus +0.178* -> +0.178*
- NA, Second floor: GPT-5.4 +0.062 -> +0.062; GPT Sol -0.034 -> -0.034; Gemini 3.1 +0.192* -> +0.192*; Gemini Carbon +0.273* -> +0.273*; Qwen3.5 +0.097 -> +0.097; Qwen3.8 -0.069 -> -0.069; Kimi K2.6 -0.004 -> -0.004; Kimi K3.1 +0.088 -> +0.088; consensus +0.161* -> +0.161*

Distances (plans and positions only):

12-05:
```
rules.json sha256 1f0c3f8b312231860ab5f95167c3ef405a54513423976914f08b278bdb2228ad; RULES_AMENDMENT_1.md sha256 64b52bbf50b1efdc81733a3f05e3a9aa499b762b36d9aebd2d8e9ddc7263a5a8
Plans and positions only; no score is read here.

Yaakov garden: 98 spots; grid 901 x 641 cells of 36.1 cm; usual spacing 10.78 m; spots that reach no other spot (guess = area mean): 0 []
Louis hall, ground floor: 58 spots; grid 817 x 901 cells of 15.2 cm; usual spacing 7.91 m; spots that reach no other spot (guess = area mean): 1 ['ג2']
Second floor: 39 spots; grid 797 x 901 cells of 10.6 cm; usual spacing 7.10 m; spots that reach no other spot (guess = area mean): 0 []
```

Now:
```
rules.json sha256 1f0c3f8b312231860ab5f95167c3ef405a54513423976914f08b278bdb2228ad; RULES_AMENDMENT_1.md sha256 64b52bbf50b1efdc81733a3f05e3a9aa499b762b36d9aebd2d8e9ddc7263a5a8
Plan lines: Ofir's glass marking, data/site/glass_ofir_2026-12-09 (scripts/ofir_glass.py).
Plans and positions only; no score is read here.

Yaakov garden: 98 spots; grid 901 x 641 cells of 36.1 cm; usual spacing 10.78 m; spots that reach no other spot (guess = area mean): 0 []
Louis hall, ground floor: 58 spots; grid 817 x 901 cells of 15.2 cm; usual spacing 7.91 m; spots that reach no other spot (guess = area mean): 1 ['ג2']
Second floor: 39 spots; grid 797 x 901 cells of 10.6 cm; usual spacing 7.10 m; spots that reach no other spot (guess = area mean): 0 []
```

Walking distances that changed (pairs of spots, both directions counted once):

- Yaakov garden: 616 of 4753 pairs changed (median change 4.1%, largest 59.3%); 0 pairs no longer connected
- Louis hall, ground floor: 0 of 1653 pairs changed (median change 0.0%, largest 0.0%); 0 pairs no longer connected
- Second floor: 0 of 741 pairs changed (median change 0.0%, largest 0.0%); 0 pairs no longer connected
