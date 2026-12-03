function uniqueSources(sources) {
  return [...new Set(sources)];
}

export function rankingMetrics(rankedSources, expectedSources, k = 4) {
  const ranking = uniqueSources(rankedSources).slice(0, k);
  const expected = new Set(expectedSources);
  const relevantRetrieved = ranking.filter((source) => expected.has(source)).length;
  const firstRelevantRank = ranking.findIndex((source) => expected.has(source));
  const idealRelevantCount = Math.min(expected.size, k);
  let dcg = 0;
  ranking.forEach((source, index) => {
    if (expected.has(source)) dcg += 1 / Math.log2(index + 2);
  });
  let idealDcg = 0;
  for (let index = 0; index < idealRelevantCount; index += 1) {
    idealDcg += 1 / Math.log2(index + 2);
  }

  return {
    precisionAtK: relevantRetrieved / k,
    recallAtK: expected.size ? relevantRetrieved / expected.size : 0,
    reciprocalRank: firstRelevantRank < 0 ? 0 : 1 / (firstRelevantRank + 1),
    ndcgAtK: idealDcg ? dcg / idealDcg : 0
  };
}

export function meanMetrics(results) {
  if (!results.length) return {};
  const keys = Object.keys(results[0]);
  return Object.fromEntries(
    keys.map((key) => [
      key,
      Number(
        (
          results.reduce((sum, result) => sum + result[key], 0) /
          results.length
        ).toFixed(4)
      )
    ])
  );
}
