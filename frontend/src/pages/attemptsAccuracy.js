// League Summary "Attempts vs. Accuracy" view: each team's net rating split into attempts and
// accuracy on 2s, 3s and free throws. The API calculates the values (compute_attempts_accuracy).

export const AA_POINTS = 'points'
export const AA_ACTUAL = 'actual'

// Smaller samples are mostly noise. In 2021-22 to 2025-26, two random 20-game samples of the
// same team had an average correlation of 0.49 per column (10 games: 0.36, 40 games: 0.63).
export const AA_MIN_GAMES = 20
export const AA_DATA_SCOPES = new Set(['all', 'garbage_filtered'])
export const AA_SHORT_RANGES = new Set(['last_10_games', 'last_15_games'])

const PREFIX = 'aa_'
const SIDES = [
  { id: 'off', label: 'Offense' },
  { id: 'def', label: 'Defense' },
]
const KINDS = [
  { id: 'p2', label: '2s', pct: '2P%', attempts: '2-point attempts', trend: 'fg2_pct', attemptsTrend: 'fg3a_rate' },
  { id: 'p3', label: '3s', pct: '3P%', attempts: '3-point attempts', trend: 'fg3_pct', attemptsTrend: 'fg3a_rate' },
  { id: 'ft', label: 'Free throws', pct: 'FT%', attempts: 'free throw attempts', trend: 'ft_pct', attemptsTrend: 'ft_rate' },
]

// [what green means, what red means]
const MEANINGS = {
  p2_off_att: ['Takes more 2s than average.', 'Takes fewer 2s. Often just means they take 3s instead.'],
  p2_off_acc: ['Makes a better percentage of 2s than average. Shot location matters too: layups go in more often than midrange shots.', 'Makes a worse percentage of 2s.'],
  p3_off_att: ['Takes more 3s than average.', 'Takes fewer 3s. Often means they play inside more.'],
  p3_off_acc: ['Makes a better percentage of 3s than average.', 'Makes a worse percentage of 3s.'],
  ft_off_att: ['Gets to the line more than average, usually by attacking the basket and drawing fouls.', 'Gets to the line less.'],
  ft_off_acc: ['Makes a better percentage of free throws than average.', 'Makes a worse percentage, leaving free points at the line.'],
  p2_def_att: ['Opponents take fewer 2s than average.', 'Opponents take more 2s. Not always bad: they may be settling for midrange shots.'],
  p2_def_acc: ['Opponents miss more of their 2s than average, often a sign of good rim protection or tough shots.', 'Opponents make a better percentage of 2s.'],
  p3_def_att: ['Opponents take fewer 3s than average.', 'Opponents take more 3s. Can be a choice, such as protecting the paint.'],
  p3_def_acc: ['Opponents make a lower percentage of 3s than average.', 'Opponents make a higher percentage of 3s.', 'Mostly luck, even over 40 games. It shows what happened, but says little about the defense or what comes next.'],
  ft_def_att: ['Sends opponents to the line less than average, usually by fouling less.', 'Gives away more free throws.'],
  ft_def_acc: ['Opponents make a lower percentage of free throws than average.', 'Opponents make a higher percentage of free throws.', 'Almost all luck: nobody guards a free throw.'],
}

const PARTS = SIDES.flatMap((side) => KINDS.flatMap((kind) => ['att', 'acc'].map((metric) => ({
  key: `${PREFIX}${kind.id}_${side.id}_${metric}`,
  field: `${kind.id}_${side.id}_${metric}`,
  side: side.id,
  kind,
  metric,
  scale: 'part',
  name: `${side.label}, ${kind.label.toLowerCase()}, ${metric === 'att' ? 'attempts' : 'accuracy'}`,
  group: { id: `aa_${side.id}_${kind.id}`, label: kind.label },
  section: { id: `aa_${side.id}`, label: side.label },
}))))

const TOTALS = [
  { field: 'off', side: 'off', label: 'Off', name: 'Total offense', scale: 'total', about: 'Adds up the six offense columns.' },
  { field: 'def', side: 'def', label: 'Def', name: 'Total defense', scale: 'total', about: 'Adds up the six defense columns.' },
  { field: 'net', side: 'net', label: 'Net', name: 'Net', scale: 'net', about: 'Point differential per 100 possessions: offense plus defense.' },
].map((total) => ({
  ...total,
  key: `${PREFIX}${total.field}`,
  group: { id: 'aa_total', label: 'Total' },
  section: { id: 'aa_total', label: '' },
}))

export const AA_TOTAL_KEYS = new Set(TOTALS.map((total) => total.key))

function buildColumns(mode) {
  return [
    { key: 'team', label: 'Team', labelLine2: '', sortable: true },
    ...[...PARTS, ...TOTALS].map((aa) => ({
      key: aa.key,
      label: aa.label || (aa.metric === 'att' ? 'Attempts' : mode === AA_ACTUAL ? aa.kind.pct : 'Accuracy'),
      labelLine2: '',
      sortable: true,
      // In points, higher is always good. In actual stats, less is good for a defense.
      higherBetter: !(mode === AA_ACTUAL && aa.side === 'def'),
      aa,
    })),
  ]
}

const COLUMNS = { [AA_POINTS]: buildColumns(AA_POINTS), [AA_ACTUAL]: buildColumns(AA_ACTUAL) }

export const getAttemptsAccuracyColumns = (mode) => COLUMNS[mode] || COLUMNS[AA_POINTS]

/** Adds the selected values to each team under the column keys, so the table can sort and show them. */
export function withAttemptsAccuracyValues(teams, mode) {
  return teams.map((team) => {
    const values = team.attempts_accuracy?.[mode] || {}
    const flat = Object.fromEntries(Object.entries(values).map(([field, value]) => [`${PREFIX}${field}`, value]))
    return { ...team, ...flat }
  })
}

export function getAttemptsAccuracyAverages(league, mode) {
  if (!league || mode !== AA_ACTUAL) return null // in points, the average is 0 by definition
  return Object.fromEntries(Object.entries(league).map(([field, value]) => [`${PREFIX}${field}`, value]))
}

function signed(value) {
  const text = Math.abs(value).toFixed(1)
  if (text === '0.0') return text
  return `${value > 0 ? '+' : '−'}${text}`
}

export function formatAttemptsAccuracy(value, aa, mode) {
  if (typeof value !== 'number') return '-'
  return mode === AA_POINTS || aa.field === 'net' ? signed(value) : value.toFixed(1)
}

// Three color scales: the 12 parts share one, so colors show which parts matter most. Off and
// Def share one. Net has its own.
export function getAttemptsAccuracyScales(teams) {
  const scales = { part: 0, total: 0, net: 0 }
  teams.forEach((team) => {
    const points = team.attempts_accuracy?.points
    if (!points) return
    ;[...PARTS, ...TOTALS].forEach(({ field, scale }) => {
      scales[scale] = Math.max(scales[scale], Math.abs(points[field]))
    })
  })
  return scales
}

/** Both modes are colored by points, so green always means good for the team. */
export function getAttemptsAccuracyTint(team, aa, scales) {
  const value = team.attempts_accuracy?.points?.[aa.field]
  const max = scales[aa.scale]
  if (typeof value !== 'number' || !max || Math.abs(value) < 0.05) return undefined
  const strength = Math.round(5 + (50 * Math.abs(value)) / max)
  return `color-mix(in srgb, var(${value > 0 ? '--color-positive' : '--color-negative'}) ${strength}%, transparent)`
}

export function getAttemptsAccuracyHeaderTooltip(aa) {
  if (aa.about) return { title: aa.name, lines: [aa.about] }
  const [green, red, note] = MEANINGS[aa.field]
  return { title: aa.name, lines: [`Green: ${green}`, `Red: ${red}`, note].filter(Boolean) }
}

export const AA_COLUMN_MEANINGS = PARTS.map((aa) => {
  const [green, red, note] = MEANINGS[aa.field]
  return { key: aa.key, name: aa.name, green, red, note }
})

const ordinal = (n) => {
  const suffix = n % 100 > 10 && n % 100 < 14 ? 'th' : ['th', 'st', 'nd', 'rd'][n % 10] || 'th'
  return `${n}${suffix}`
}

export function getAttemptsAccuracyCellTooltip(team, aa, teams, league, trendLabel) {
  const points = team.attempts_accuracy?.points?.[aa.field]
  const actual = team.attempts_accuracy?.actual?.[aa.field]
  if (typeof points !== 'number' || typeof actual !== 'number') return null
  const average = league?.[aa.field] ?? 0
  const offense = aa.side === 'off'
  let line = 'Point differential per 100 possessions.'
  if (aa.metric === 'att') {
    line = `${offense ? 'Takes' : 'Opponents take'} ${actual.toFixed(1)} ${aa.kind.attempts} per 100 possessions (average ${average.toFixed(1)}).`
  } else if (aa.metric === 'acc') {
    line = `${offense ? 'Shoots' : 'Opponents shoot'} ${actual.toFixed(1)}% on ${aa.kind.label.toLowerCase()} (average ${average.toFixed(1)}%).`
  } else if (aa.field !== 'net') {
    line = `${offense ? 'Scores' : 'Allows'} ${actual.toFixed(1)} points per 100 possessions (average ${average.toFixed(1)}).`
  }
  const rank = 1 + teams.filter((other) => (other.attempts_accuracy?.points?.[aa.field] ?? -Infinity) > points + 1e-6).length
  return {
    title: `${team.team}: ${aa.name}`,
    lines: [
      line,
      `${signed(points)} points vs. average, ${ordinal(rank)} of ${teams.length}.`,
      `Click to open Statistical Trends: ${trendLabel}`,
    ],
  }
}

export function getAttemptsAccuracyTrendStat(columnKey) {
  const part = PARTS.find(({ key }) => key === columnKey)
  if (part) return `${part.side === 'def' ? 'opp_' : ''}${part.metric === 'acc' ? part.kind.trend : part.kind.attemptsTrend}`
  return { aa_off: 'off_rating', aa_def: 'def_rating', aa_net: 'net_rating' }[columnKey] || ''
}
