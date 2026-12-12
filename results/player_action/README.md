# Joint and two-stage player–action forecasts

## Configuration

Compare PLACE with a two-stage forecast on the same matches. Player-informed LEM predicts the action. An action-conditioned feature GBDT predicts the actor for each possible action. Their product gives the two-stage joint distribution. Two further controls multiply the marginals of separately trained actor and action models, or PLACE's own marginals.

Score the true actor–action pair on unique targets with a named actor and known zone. On shots, crosses and through balls from that set, score the actor conditional on the observed action class. Report NLL and descriptive Top-1 for each endpoint. The [six NLL comparisons per league](../../docs/PROTOCOL.md#forecast-comparisons) share a Bonferroni family. Three pooled training seeds score 278 development matches and 276 sealed matches, with 10,000 and 100,000 paired whole-match resamples, respectively.

## Results

### Sealed

The pair comparison used 319,208 targets with a named actor and known zone. The conditional actor comparison used the 17,983 shots, crosses and through balls in that set. Each range gives the smallest and largest league gain in nats per query.

| Comparator | Actor–action pair | Actor given the observed action |
|---|---:|---:|
| Two-stage forecast | 0.1635–0.1922 | 0.0961–0.1167 |
| Independent actor and action models | 0.3936–0.4189 | 0.6268–0.6507 |
| Product of PLACE marginals | 0.2305–0.2423 | 0.5366–0.5632 |

The gain is comparator NLL minus PLACE NLL. All 30 Bonferroni-adjusted 95% intervals had positive lower bounds. Given the observed action, PLACE ranked the true actor first on 54.52–55.56% of queries across leagues, compared with 53.15–53.87% for the two-stage model. [Per-league comparisons and sample sizes](sealed/RESULTS.md) · [Full-precision scores](sealed/scores.csv)

### Development

Comparator minus PLACE NLL, in nats per query. Each range spans the five leagues.

| Comparator | Actor–action pair | Actor given the observed action |
|---|---:|---:|
| Two-stage forecast | 0.1630–0.1784 | 0.0899–0.1177 |
| Independent actor and action models | 0.4024–0.4204 | 0.6343–0.6475 |
| Product of PLACE marginals | 0.2346–0.2495 | 0.5452–0.5569 |

All 30 adjusted intervals had positive lower limits. Given a shot, cross or through ball, Top-1 was 53.84–57.40% for PLACE and 51.75–54.91% for the two-stage model. [All comparisons and sample sizes](development/RESULTS.md) · [Numerical scores](development/scores.csv) · [Descriptive results by action class](by_action/README.md)

## Conclusions

### Sealed

In all five leagues, PLACE improved identification of the player even when both methods knew the action class. Holding PLACE's actor and action marginals fixed, retaining the dependence between them also reduced pair NLL in every league.

### Development

PLACE reduced the joint actor–action loss relative to the two-stage model in each league. Its actor forecast also had lower loss when both methods were given the observed action on the shot, cross and through-ball subset.
