-- Fail closed if a recorded capture cannot be reconciled. Optional feeds may be absent.
-- No raw lines, identifiers or prices in diagnostics.
with observed as (
    select
        count(*) filter (where game_date = date '2026-12-08' and player_id is not null) as first_night,
        count(*) filter (where game_date = date '2026-12-16') as second_night,
        count(*) filter (where game_date = date '2026-12-16' and player_id is not null) as matched_rows
    from {{ ref('slv_lines') }}
    where source = 'api'
),

quarantine as (
    select
        count(*) as isolated,
        count(*) filter (where prediction_generated_at < snapshot_at_utc) as valid_pairs
    from {{ ref('int_ledger_quarantine') }}
),

archive as (
    select
        count(*) as originals,
        count(distinct player_id) as players,
        count(*) filter (
            where date = date '2026-12-16' and cast(generated_at as timestamp) < timestamp '2026-12-16 09:00:47'
        ) as pre_capture
    from {{ ref('brz_ledger_archive') }}
),

ledger as (
    select
        count(*) filter (where game_date = date '2026-12-08') as leaks,
        count(*) filter (
            where game_date = date '2026-12-16' and has_prediction and prediction_before_line
            and snapshot_at_utc = timestamp '2026-12-16 09:00:47'
            and capture_id = '2026-12-16-capture_policy_v1-schedule'
        ) as paired,
        count(*) filter (where game_date = date '2026-12-16') as retained
    from {{ ref('fct_paper_bet') }}
    where source = 'api'
)

select o.*, q.*, a.*, l.*
from observed as o
cross join quarantine as q
cross join archive as a
cross join ledger as l
where q.valid_pairs > 0 or l.leaks > 0
    or (a.originals > 0 and (o.first_night = 0 or o.second_night = 0))
    or (o.first_night > 0 and (o.first_night <> 31 or q.isolated <> 31))
    or (o.second_night > 0 and (
        a.originals <> 396 or a.players <> 396 or a.pre_capture <> 396 or l.paired = 0 or l.retained <> o.matched_rows
    ))
