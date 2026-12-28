// Below this many games, the league average is not stable (about the first week of a season).
const MIN_STABLE_LEAGUE_GAMES = 50

function SmallSampleNote({ leagueGames, className }) {
  if (!leagueGames || leagueGames >= MIN_STABLE_LEAGUE_GAMES) return null
  return (
    <p className={className}>
      Small sample: the league averages for this period are based on only {leagueGames}{' '}
      {leagueGames === 1 ? 'game' : 'games'}, so treat the contributions as rough.
    </p>
  )
}

export default SmallSampleNote
