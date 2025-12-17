async function translateText() {
  const text = document.getElementById("inputText").value;
  const source = document.getElementById("sourceLang").value;
  const target = document.getElementById("targetLang").value;

  const url = `https://translation.googleapis.com/language/translate/v2?key=YOUR_API_KEY`;

  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      q: text,
      source: source,
      target: target,
      format: "text"
    })
  });

  const data = await response.json();
  document.getElementById("outputText").value =
    data.data.translations[0].translatedText;
}

function copyText() {
  const output = document.getElementById("outputText");
  output.select();
  document.execCommand("copy");
  alert("Copied to clipboard!");
}
