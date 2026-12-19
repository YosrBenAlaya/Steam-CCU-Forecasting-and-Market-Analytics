# Steam Game Launch Advisor - Frontend

The frontend is a React and TypeScript application built with Vite.

It provides the user interface for monthly average concurrent-player (CCU) forecasting and similar-game comparison.

## Main Sections

- **Overview:** Project summary, dataset insights, and model information.
- **Data Analysis:** Dataset characteristics, validation, and model evaluation.
- **Predict:** Submit six consecutive monthly average-player observations to forecast the next calendar month.
- **Game Comparison:** Explore similar Steam games and compare their player activity.
- **Reports:** Generate and export forecast and comparison reports.

## Requirements

- Node.js
- npm

## Installation

From the project root:

    npm --prefix frontend install

## Development

    npm --prefix frontend run dev

## Available Commands

| Command | Purpose |
|---|---|
| `npm --prefix frontend run dev` | Start the development server |
| `npm --prefix frontend run build` | Type-check and build the production frontend |
| `npm --prefix frontend run lint` | Run Oxlint |
| `npm --prefix frontend test` | Run frontend tests |
| `npm --prefix frontend run preview` | Preview the production build |

## Backend

The frontend requires the FastAPI backend for forecasting, game recommendations, and analysis data.

See the root project README for backend installation and startup instructions.
