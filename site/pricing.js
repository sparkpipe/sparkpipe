window.SP_PRICING = {
  "vatRate": 0.1,
  "swiftVatRate": 0,
  "hoursFrom": "2027-01-04",
  "weeksFrom": "2027-01-04",
  "fleets": [
    {"id": "F1A", "name": "Fleet 1A", "kind": "16 Sparks", "state": "building", "rate": 1, "hourFleet": false, "pair": "F1B", "storageTB": 56},
    {"id": "F1B", "name": "Fleet 1B", "kind": "16 Sparks", "state": "serving", "rate": 1, "hourFleet": true, "pair": "F1A", "storageTB": 56},
    {"id": "F2A", "name": "Fleet 2A", "kind": "16 Sparks", "state": "building", "rate": 1, "hourFleet": false, "pair": "F2B", "storageTB": 56},
    {"id": "F2B", "name": "Fleet 2B", "kind": "16 Sparks", "state": "building", "rate": 1, "hourFleet": true, "pair": "F2A", "storageTB": 56},
    {"id": "F3A", "name": "Fleet 3A", "kind": "16 Sparks", "state": "building", "rate": 1, "hourFleet": false, "pair": "F3B", "storageTB": 56},
    {"id": "F3B", "name": "Fleet 3B", "kind": "16 Sparks", "state": "building", "rate": 1, "hourFleet": true, "pair": "F3A", "storageTB": 56},
    {"id": "F4A", "name": "Fleet 4A", "kind": "16 Sparks", "state": "building", "rate": 1, "hourFleet": false, "pair": "F4B", "storageTB": 56},
    {"id": "F4B", "name": "Fleet 4B", "kind": "16 Sparks", "state": "building", "rate": 1, "hourFleet": true, "pair": "F4A", "storageTB": 56}
  ],
  "models": [
    { "id": "kimi-k3.1-pro", "name": "Kimi K3.1 Pro", "decode": 13.1, "prefill": 556, "rais": 57.83 },
    { "id": "kimi-k3", "name": "Kimi K3", "decode": 16.5, "prefill": 770, "rais": 56.69 },
    { "id": "glm-5.3", "name": "GLM 5.3", "decode": 24.2, "prefill": 1139, "rais": 41.70 },
    { "id": "glm-5.3-flash", "name": "GLM 5.3 Flash", "decode": 53.7, "prefill": 2840, "rais": 47.80 },
    { "id": "deepseek-v4.1-flash", "name": "DeepSeek V4.1 Flash", "decode": 56.1, "prefill": 12014, "rais": 54.93 },
    { "id": "k-exaone-2.0", "name": "K-EXAONE 2.0", "decode": 27.6, "prefill": 966, "rais": 63.30 },
    { "id": "a.x-k2", "name": "A.X K2", "decode": 33.3, "prefill": 1352, "rais": 44.52 },
    { "id": "solar-open-2", "name": "Solar Open 2", "decode": 62.0, "prefill": 3026, "rais": 53.39 },
    { "id": "motif-3", "name": "Motif 3", "decode": null, "prefill": null, "rais": null },
    { "id": "inkling-2-mini", "name": "Inkling 2 Mini", "decode": null, "prefill": null, "rais": null },
    { "id": "mimo-v2.6-pro", "name": "MiMo V2.6 Pro", "decode": 30.0, "prefill": 1048, "rais": 45.04 },
    { "id": "mimo-v2.6-flash", "name": "MiMo V2.6 Flash", "decode": 60.0, "prefill": 2614, "rais": 41.05 },
    { "id": "gemma-4-31b", "name": "Gemma 4 31B", "decode": 35.8, "prefill": 1816, "rais": 46.74 },
    { "id": "gemma-4-26b-a4b", "name": "Gemma 4 26B A4B", "decode": 97.3, "prefill": 5203, "rais": 39.60 },
    { "id": "ling-3.0-flash", "name": "Ling 3.0 Flash", "decode": 78.8, "prefill": 6507, "rais": 47.01 },
    { "id": "ling-3.0-flash-fin", "name": "Ling 3.0 Flash Finance", "decode": 85.8, "prefill": 7255, "rais": 51.07 },
    { "id": "ling-3.1-flash", "name": "Ling 3.1 Flash", "decode": 38.2, "prefill": 2486, "rais": 48.20 },
    { "id": "ling-3.2-air", "name": "Ling 3.2 Air", "decode": 112.4, "prefill": 7766, "rais": 44.40 },
    { "id": "sage-s2.1-flash", "name": "Sage S2.1 Flash", "decode": 68.3, "prefill": 3059, "rais": 53.30 },
    { "id": "laguna-s-2.1", "name": "Laguna S 2.1", "decode": 49.6, "prefill": 3244, "rais": 45.27 },
    { "id": "muse-glimmer-30b", "name": "Muse Glimmer 30B", "decode": 41.1, "prefill": 2317, "rais": 50.70 },
    { "id": "hy4-preview", "name": "Hunyuan Hy4 Preview", "decode": 16.3, "prefill": 1068, "rais": 45.64 },
    { "id": "hy4-fp8", "name": "Hunyuan Hy4 FP8", "decode": 15.4, "prefill": 1185, "rais": 44.16 },
    { "id": "qwen3.8-27b", "name": "Qwen 3.8 27B", "decode": 43.7, "prefill": 2427, "rais": 50.11 },
    { "id": "qwen3.8-max", "name": "Qwen 3.8 Max", "decode": 14.2, "prefill": 789, "rais": 58.53 }
  ],
  "hc": {
    "prices": [
      {
        "from": 1,
        "usd": 20,
        "krw": 27200
      },
      {
        "from": 144,
        "usd": 15,
        "krw": 20400
      }
    ],
    "min": 1,
    "validityMonths": 12
  },
  "bookings": {
    "hourHC": 1,
    "weekHC": 144,
    "discounts": [
      {
        "weeks": 4,
        "off": 0.05
      },
      {
        "weeks": 13,
        "off": 0.1
      },
      {
        "weeks": 26,
        "off": 0.15
      },
      {
        "weeks": 52,
        "off": 0.2
      }
    ],
    "maxWeeksAhead": 52,
    "hourFleetDaysAhead": 7,
    "hourFleetHoursPerWeek": 24,
    "openHourShare": 0.25,
    "maintenanceHoursPerWeek": 3
  }
};
