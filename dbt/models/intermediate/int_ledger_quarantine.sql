-- Capture 48003362196 preceded the first slate for this date (run 48167362493).
-- Keep the original pairing visible in coverage. Every other ordering error still fails.
{{ config(meta={'export': false}) }}

select
    l.game_date,
    l.season,
    l.capture_id,
    l.source,
    l.book,
    l.market,
    l.player_id,
    l.snapshot_at_utc,
    p.prediction_generated_at,
    coalesce(l.snapshot_at_utc < coalesce(l.commence_time_utc, p.tip_off_utc), false) as line_before_tipoff
from {{ ref('slv_lines') }} as l
inner join {{ ref('fct_prediction') }} as p
    on l.game_date = p.game_date and l.player_id = p.player_id
where l.source = 'api' and l.market = 'player_points' and p.run_kind = 'nightly' and p.pred_pts is not null
    and l.game_date = date '2026-12-08' and l.capture_id = '2026-12-08-capture_policy_v1-schedule'
    and l.snapshot_at_utc = timestamp '2026-12-08 06:35:11'
    and p.prediction_generated_at between timestamp '2026-12-08 21:38:47' and timestamp '2026-12-08 21:40:47'
    and p.prediction_generated_at >= l.snapshot_at_utc
