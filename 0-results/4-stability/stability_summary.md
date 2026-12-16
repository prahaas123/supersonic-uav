# Aircraft Stability Summary

| Metric | Launch (M0.1) | Subsonic Climb (M0.2–0.9) | Transonic (M1.2) | Cruise (M1.5 Start → End) |
| --- | ---: | ---: | ---: | ---: |
| **Static Margin** | **$-6.6\%$** | **$+3.1\%$ to $+7.3\%$** | **$+21.9\%$** | **$+19.7\% \to +6.4\%$** |
| **Short-Period Damping** | $t_2 = 218\text{ ms}$ | $\zeta_{\text{sp}}^* = 0.26\text{–}0.52$ | $\zeta_{\text{sp}}^* = 0.14$ | $\zeta_{\text{sp}}^* = 0.11 \to 0.21$ |
| **M1.5 Directional $C_{n_\beta}$** | — | — | — | $+9.23 \to +5.88\times 10^{-4}\text{/deg}$ |
| **M1.5 Dutch-Roll Damping** | — | — | — | $\zeta_{\text{dr}}^* = 0.024 \to 0.033$ |

- **Static stability:** Longitudinally stable from M0.2 through M1.5 end-of-cruise (`+6.4%` SM) and directionally stable ($C_{n_\beta} > 0$, $C_{n_\beta,\text{dyn}} > 0$) throughout cruise. Cruise trim moment is near zero ($C_{m_0} = +0.001$).
- **SAS requirements:** Pitch SAS is needed to stabilize M0.1 launch and add supersonic pitch damping ($\zeta_{\text{sp}}^* < 0.30$); a yaw damper is needed for lightly damped supersonic Dutch roll ($\zeta_{\text{dr}}^* < 0.08$).

| | |
| --- | --- |
| ![Pitching moment curves](pitching_moment.png) | ![Neutral point, center of pressure, and CG](neutral_point_and_cp.png) |
| ![Longitudinal static margin](static_margin.png) | ![M1.5 directional stability](directional_stability_m15.png) |

![Side-view internal component layout](component_layout.png)
