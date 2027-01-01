import SlateAnalysis from '@/components/SlateAnalysis'

export const metadata = { title: 'Fantasy start or sit | NBA Stat Predictor' }

export default function ComparePage() {
  return (
    <div className="mx-auto max-w-4xl space-y-5">
      <h1 className="text-3xl font-bold">Fantasy start or sit</h1>
      <p className="max-w-3xl text-text-secondary">
        Compare two players across points, rebounds and assists. Test a change in minutes
        and see how the same scoring rules worked on recent slates. Check injuries and
        confirmed lineups separately.
      </p>
      <SlateAnalysis mode="compare" />
    </div>
  )
}
