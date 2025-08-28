# ReWOO Agent with LangGraph

This repository implements a Reasoning without Observation (ReWOO) agent using LangGraph that combines ReWOO planning with React agents for execution.

## Overview

```.env
TAVILY_API_KEY=
OPENAI_BASE_URL=
OPENAI_API_KEY=
```

use the following command to run the agent:
```bash
BG_JOB_ISOLATED_LOOPS=true langgraph dev --host localhost
```

The ReWOO agent consists of three main components:
1. **Planner**: Generates a step-by-step plan with tool calls and variable substitutions
2. **Executor**: Executes React agents based on the plan
3. **Solver**: Generates the final answer based on agent results

## Features

- Reduced token consumption and execution time through single-pass planning
- Variable substitution for efficient tool usage
- Multi-agent support (Google search and LLM reasoning)
- LangGraph-based implementation for easy deployment and extension

## Installation

```bash
pip install -r requirements.txt
```

## Setup

1. Set your API keys in a `.env` file or as environment variables:
   ```bash
   TAVILY_API_KEY=your_tavily_api_key
   OPENAI_API_KEY=your_openai_api_key
   OPENAI_BASE_URL=your_base_url
   ```

2. Or run the configuration script:
   ```python
   python config.py
   ```

## Example Output

For the task "cách setup tailwind với reactjs", the agent will:
1. Create a plan with steps to find Tailwind CSS setup instructions for React.js
2. Execute search agents to gather information
3. Generate the final answer

The final output is:

1. Tạo dự án CRA (nếu chưa có):  
   npx create-react-app my-project && cd my-project

2. Cài đặt Tailwind và CRACO:  
   npm install -D tailwindcss@latest @craco/craco  
   npx tailwindcss init

3. Cấu hình tailwind.config.js:  
   module.exports = {  
     content: ["./src/**/*.{js,jsx,ts,tsx}"],  
     theme: { extend: {} },  
     plugins: [],  
   };

4. Thêm chỉ thị Tailwind vào src/index.css:  
   @tailwind base;  
   @tailwind components;  
   @tailwind utilities;

5. Cấu hình CRACO (craco.config.js):  
   module.exports = {  
     style: {  
       postcss: {  
         plugins: { tailwindcss: {} },  
       },  
     },  
   };

6. Cập nhật scripts trong package.json:  
   "scripts": {  
     "start": "craco start",  
     "build": "craco build",  
     "test": "craco test"  
   }

7. Khởi động ứng dụng:  
   npm start

⚠️ Lưu ý: CRA hỗ trợ PostCSS hạn chế. Nên dùng Vite để tích hợp Tailwind tốt hơn.
