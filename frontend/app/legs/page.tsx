import SlateAnalysis from '@/components/SlateAnalysis'

export const metadata = { title: 'Player prop scenarios | NBA Stat Predictor' }

export default function LegsPage() {
  return (
    <div className="mx-auto max-w-5xl space-y-5">
      <h1 className="text-3xl font-bold">Evaluate parlay legs</h1>
      <p className="max-w-3xl text-text-secondary">
        Check an individual line, then see how often several legs would have cleared together in similar games.
        These experimental estimates assume the player appears. There is no live injury or odds feed here.
        Your entries stay in this tab.
      </p>
      <SlateAnalysis mode="legs" />
    </div>
  )
}
