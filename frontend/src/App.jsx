import React, { useState } from "react";
import TrafficMap from "./TrafficMap"; // Your map component
import routeData from "./route.json"; // The JSON you made

const App = () => {
  const [selectedRoute, setSelectedRoute] = useState(
    routeData.features[0].properties.id,
  );
  const [selectedTime, setSelectedTime] = useState("08:30");
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);

  const handlePredict = async () => {
    setLoading(true);

    try {
      // 1. Send data to your Python API
      const response = await fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          route_id: selectedRoute,
          time: selectedTime,
          base_traffic: routeData.features.find(
            (f) => f.properties.id === selectedRoute,
          ).properties.base_traffic,
        }),
      });

      // 2. Get the prediction back
      const data = await response.json();

      // 3. Update the UI
      let colorClass = "text-blue-500";
      if (data.status === "Severe") colorClass = "text-red-500";
      if (data.status === "Normal") colorClass = "text-green-500";

      setPrediction({
        score: data.predicted_congestion,
        status: data.status,
        color: colorClass,
      });
    } catch (error) {
      console.error("API Error:", error);
      alert("Make sure your Python API is running!");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="flex h-screen bg-gray-950 text-white font-sans p-4 gap-4">
      {/* LEFT SIDEBAR: Control Panel */}
      <div className="w-1/3 bg-gray-900 rounded-2xl p-6 shadow-2xl border border-gray-800 flex flex-col">
        <h1 className="text-3xl font-bold mb-2 bg-gradient-to-r from-blue-400 to-emerald-400 bg-clip-text text-transparent">
          CityFlow AI
        </h1>
        <p className="text-gray-400 mb-8 text-sm">
          LSTM-GRU Traffic Prediction Engine
        </p>

        {/* Inputs */}
        <div className="space-y-6 flex-grow">
          <div>
            <label className="block text-sm font-medium text-gray-400 mb-2">
              Select Route
            </label>
            <select
              className="w-full bg-gray-800 border border-gray-700 rounded-lg p-3 text-white focus:ring-2 focus:ring-blue-500 outline-none"
              value={selectedRoute}
              onChange={(e) => setSelectedRoute(e.target.value)}
            >
              {routeData.features.map((feature) => (
                <option
                  key={feature.properties.id}
                  value={feature.properties.id}
                >
                  {feature.properties.name}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-sm font-medium text-gray-400 mb-2">
              Time of Day
            </label>
            <input
              type="time"
              value={selectedTime}
              onChange={(e) => setSelectedTime(e.target.value)}
              className="w-full bg-gray-800 border border-gray-700 rounded-lg p-3 text-white focus:ring-2 focus:ring-blue-500 outline-none"
            />
          </div>

          <button
            onClick={handlePredict}
            className="w-full bg-blue-600 hover:bg-blue-500 text-white font-bold py-4 rounded-xl transition-all shadow-lg shadow-blue-500/30"
          >
            {loading ? "Running Neural Net..." : "Predict Congestion"}
          </button>
        </div>

        {/* Results Card */}
        {prediction ? (
          <div className="mt-8 bg-gray-800 rounded-xl p-5 border border-gray-700 text-center animate-fade-in">
            <h3 className="text-gray-400 text-sm uppercase tracking-wider mb-1">
              Forecast
            </h3>
            <p className={`text-3xl font-bold ${prediction.color}`}>
              {prediction.status}
            </p>
            <p className="text-gray-500 mt-2 text-sm">
              Confidence: {(prediction.score * 100).toFixed(1)}%
            </p>
          </div>
        ):(<div className="mt-8 border-2 border-dashed border-gray-700 rounded-xl p-5 text-center flex flex-col items-center justify-center text-gray-500">
             <svg className="w-8 h-8 mb-2 opacity-50" fill="none" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M9 20l-5.447-2.724A1 1 0 013 16.382V5.618a1 1 0 011.447-.894L9 7m0 13l6-3m-6 3V7m6 10l4.553 2.276A1 1 0 0021 18.382V7.618a1 1 0 00-.553-.894L15 4m0 13V4m0 0L9 7"></path></svg>
             <p className="text-sm">Select parameters to run the temporal forecast.</p>
          </div>)}
      </div>

      {/* RIGHT SIDE: The Map */}
      <div className="w-2/3 h-full rounded-2xl overflow-hidden shadow-2xl">
        <TrafficMap currentRoute={selectedRoute} />
      </div>
    </div>
  );
};

export default App;
