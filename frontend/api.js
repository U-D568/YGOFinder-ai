// Calls to backend/ (POST /cards/search).

/** The closest cards, closest first: [{ similarity, card }]. Empty if the backend has none. */
export async function searchCards(backendUrl, embedding, limit = 5) {
  const response = await fetch(`${backendUrl}/cards/search`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ embedding, limit }),
  });
  if (!response.ok) throw new Error(`backend responded ${response.status}`);
  return (await response.json()).results;
}
