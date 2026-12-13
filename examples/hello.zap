let items = ["Alpha", "Beta", "Gamma"]
let count = #items
say "First item: {items[1]} (total: {count})"

fn shout(text) {
    return text.upper() + "!"
}

let loud = items[1] |> shout
loud |> say

let weather = fetch "https://api.open-meteo.com/v1/forecast?latitude=24.48&longitude=86.70&current_weather=true"
let temp = weather.current_weather.temperature
say "Temperature: {temp}C"

let runs = store.get("runs", 0) + 1
store.set("runs", runs)
say "Total runs: {runs}"

serve on 8080 {
    route "/" -> html {
        <!DOCTYPE html>
        <html>
            <head>
                <title>Zap Test</title>
            </head>
            <body style="font-family: sans-serif; padding: 2rem;">
                <h1>Zap is Running</h1>
                <p>First item: {items[1]} (total: {count})</p>
                <p>Piped value: {loud}</p>
                <p>Temperature: {temp}C</p>
                <p>Total runs: {runs}</p>
            </body>
        </html>
    }
    route "/api/status" -> return { status: "ok", runs: runs, temp: temp }
}
