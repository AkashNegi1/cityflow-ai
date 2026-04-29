import React from "react";
import { MapContainer, TileLayer, GeoJSON } from "react-leaflet";
import "leaflet/dist/leaflet.css";
import routeData from "./route.json";

const TrafficMap = ({ currentRoute }) => {
  const chandigarhCoords = [30.7333, 76.7794];

  // 1. Filter the GeoJSON to ONLY include the selected route
  const filteredRouteData = {
    ...routeData,
    features: routeData.features.filter(
      (feature) => feature.properties.id === currentRoute,
    ),
  };

  const styleRoute = (feature) => {
    const traffic = feature.properties.base_traffic;
    let color = "#3b82f6"; // blue-500

    if (traffic === "severe") color = "#ef4444"; // red-500
    if (traffic === "high") color = "#f97316"; // orange-500
    if (traffic === "medium") color = "#eab308"; // yellow-500

    // Increased weight from 6 to 10, and opacity to 1.0 (solid)
    return { color: color, weight: 10, opacity: 1.0 };
  };

  const onEachRoute = (feature, layer) => {
    if (feature.properties && feature.properties.name) {
      layer.bindPopup(
        `<div class="font-sans">
          <b class="text-gray-900">${feature.properties.name}</b><br/>
          <span class="text-gray-600 text-sm">Type: ${feature.properties.route_type}</span>
        </div>`,
      );
    }
  };

  return (
    <div className="h-full w-full rounded-2xl overflow-hidden shadow-2xl border border-gray-800">
      <MapContainer
        center={chandigarhCoords}
        zoom={12}
        className="h-full w-full z-0"
      >
        <TileLayer
          url="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png"
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
        />

        {/* 
          CRITICAL HACKATHON TRICK: 
          Adding key={currentRoute} forces Leaflet to destroy the old line 
          and draw the new one whenever the dropdown changes!
        */}
        <GeoJSON
          key={currentRoute}
          data={filteredRouteData}
          style={styleRoute}
          onEachFeature={onEachRoute}
        />
      </MapContainer>
    </div>
  );
};

export default TrafficMap;
