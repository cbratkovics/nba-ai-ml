import type { DecisionRow, Population, Target } from './data'

/** Send the table only the selected policy's calls. The other policy and
 * confidence bands are not displayed and need not cross the client boundary. */
export function decisionRows(rows: DecisionRow[], population: Population) {
  return rows.map(({ player_id, game_id, player_name, team, opponent, home, targets }) => ({
    key: `${player_id}-${game_id}`,
    player_name, team, opponent, home,
    pts_pred: targets.pts.prediction,
    reb_pred: targets.reb.prediction,
    ast_pred: targets.ast.prediction,
    pts_base: targets.pts.baseline_last10,
    reb_base: targets.reb.baseline_last10,
    ast_base: targets.ast.baseline_last10,
    pts_edge: targets.pts.edge,
    reb_edge: targets.reb.edge,
    ast_edge: targets.ast.edge,
    pts_call: targets.pts.populations[population].call,
    reb_call: targets.reb.populations[population].call,
    ast_call: targets.ast.populations[population].call,
  }))
}

export type DecisionTableRow = ReturnType<typeof decisionRows>[number]

export function comparison(r: DecisionTableRow, t: Target) {
  return `${r[`${t}_pred`].toFixed(1)} vs ${r[`${t}_base`]?.toFixed(1) ?? 'n/a'}`
}
