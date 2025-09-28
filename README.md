# Autonomous Investment Research Agent
USD / AI agent project / NLP

A sophisticated agentic AI system that autonomously researches financial markets using advanced workflow patterns and self-improving capabilities.

## 🎯 Overview

This autonomous investment research agent demonstrates cutting-edge agentic AI capabilities including:

- **Autonomous Planning**: Creates research plans based on objectives
- **Dynamic Tool Usage**: Selects and uses appropriate tools dynamically
- **Self-Reflection**: Assesses quality of its own output
- **Learning**: Improves performance across runs through memory
- **Advanced Workflow Patterns**: Implements Prompt Chaining, Routing, and Evaluator-Optimizer patterns

## 🏗️ Architecture

### Core Components

1. **[`core_agent.py`](core_agent.py)** - Main autonomous agent with planning, reflection, and learning
2. **[`data_sources.py`](data_sources.py)** - Data collection tools (Yahoo Finance, News, Technical Analysis)
3. **[`workflow_patterns.py`](workflow_patterns.py)** - Advanced workflow pattern implementations
4. **[`main_orchestrator.py`](main_orchestrator.py)** - Main orchestrator integrating all components

### Agentic AI Capabilities (33.8% of Requirements)

#### 1. Autonomous Planning
- **Research Plan Generation**: Agent creates step-by-step research plans based on objectives
- **Dynamic Step Selection**: Chooses appropriate analysis steps based on objectives and past experience
- **Priority Assessment**: Calculates research priority based on urgency and market conditions
- **Time Estimation**: Estimates execution time for research plans

#### 2. Dynamic Tool Usage
- **Tool Registry**: Maintains registry of available analysis tools
- **Context-Aware Selection**: Selects tools based on research objectives and data availability
- **Parameter Optimization**: Dynamically adjusts tool parameters based on context
- **Error Handling**: Gracefully handles tool failures and adapts execution

#### 3. Self-Reflection
- **Quality Assessment**: Evaluates analysis quality across multiple dimensions
  - Completeness (25%)
  - Accuracy (30%)
  - Relevance (25%)
  - Actionability (20%)
- **Feedback Generation**: Provides specific feedback on analysis weaknesses
- **Confidence Scoring**: Calculates confidence in analysis results

#### 4. Learning Across Runs
- **Memory Management**: SQLite database stores analysis experiences
- **Pattern Recognition**: Identifies successful and failed analysis patterns
- **Performance Tracking**: Tracks quality scores over time
- **Adaptive Improvement**: Uses past experiences to improve future analyses

### Workflow Patterns (33.8% of Requirements)

#### 1. Prompt Chaining: News → Preprocess → Classify → Extract → Summarize

```python
# 5-Step Chain Implementation
Step 1: Ingest News        # Validate and structure news data
Step 2: Preprocess         # Clean text, extract keywords, calculate readability
Step 3: Classify           # Classify by type, sentiment, relevance, urgency
Step 4: Extract            # Extract entities, metrics, events, opinions
Step 5: Summarize          # Generate insights, recommendations, risk assessment
```

**Features:**
- **Comprehensive Processing**: Each step builds on previous results
- **Error Recovery**: Continues processing even if individual steps fail
- **Quality Metrics**: Tracks processing time and success rates
- **Rich Output**: Generates executive summaries, insights, and recommendations

#### 2. Routing: Content → Specialist Selection → Multi-Expert Analysis

```python
# Specialist Routing System
EarningsSpecialist    # Handles earnings-related analysis
NewsSpecialist        # Processes news sentiment and themes
MarketSpecialist      # Performs technical and market analysis
```

**Features:**
- **Intelligent Routing**: Routes requests to appropriate specialists based on content
- **Multi-Specialist Analysis**: Engages multiple specialists simultaneously
- **Consensus Building**: Combines specialist results into unified analysis
- **Confidence Weighting**: Weights specialist opinions by confidence scores

#### 3. Evaluator-Optimizer: Generate → Evaluate → Refine

```python
# Quality-Driven Optimization Loop
1. Generate Analysis     # Initial analysis generation
2. Evaluate Quality      # Multi-dimensional quality assessment
3. Identify Weaknesses   # Specific improvement areas
4. Optimize Content      # Targeted improvements
5. Re-evaluate          # Verify improvements
```

**Features:**
- **Iterative Improvement**: Up to 3 optimization iterations
- **Quality Thresholds**: Stops when quality targets are met
- **Targeted Optimization**: Addresses specific weaknesses
- **Improvement Tracking**: Measures quality improvements

## 📊 Technology Stack

### Data Sources & APIs
- **Yahoo Finance** (`yfinance`) - Stock prices, financials, company info
- **News Analysis** - Financial news sentiment and theme extraction
- **Technical Analysis** - RSI, MACD, Moving Averages, Bollinger Bands
- **Fundamental Analysis** - P/E, ROE, Debt ratios, growth metrics

### AI & NLP Technologies
- **TextBlob** - Sentiment analysis and text processing
- **scikit-learn** - Machine learning utilities
- **NLTK** - Natural language processing
- **Custom NLP** - Financial keyword extraction and classification

### Data Management
- **SQLite** - Agent memory and learning storage
- **Pandas** - Data manipulation and analysis
- **JSON** - Configuration and result serialization

### Visualization & Reporting
- **Matplotlib/Seaborn** - Chart generation
- **Plotly** - Interactive visualizations
- **JSON Reports** - Structured analysis output

## 🚀 Quick Start

### Installation

```bash
# Clone or create the project directory
cd investment_research_agent

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```python
from main_orchestrator import InvestmentResearchOrchestrator

# Initialize the orchestrator
orchestrator = InvestmentResearchOrchestrator()

# Research a stock with autonomous capabilities
results = orchestrator.research_stock(
    symbol="AAPL",
    objectives=[
        "Analyze investment potential and valuation",
        "Assess technical momentum and entry points",
        "Evaluate news sentiment and market positioning"
    ],
    use_prompt_chaining=True,
    use_routing=True,
    use_optimization=True
)

# Access results
final_analysis = results['final_analysis']
print(f"Key Insights: {final_analysis['key_insights']}")
print(f"Recommendations: {final_analysis['recommendations']}")
```

### Demo Script

```bash
# Run the comprehensive demo
python demo.py
```

## 📈 Example Output

```
🔍 RESEARCHING: AAPL
📊 RESEARCH RESULTS FOR AAPL
✅ Status: SUCCESS
🔧 Workflows executed: 4
📈 Success rate: 3/4
🎯 Overall confidence: 87.2%

💡 Key Insights:
1. Strong earnings momentum continues
2. Technical momentum building
3. Positive news sentiment

🎯 Recommendations:
1. Consider position ahead of next earnings
2. Watch for breakout above resistance
3. Monitor key risk indicators

🔄 WORKFLOW PATTERN DEMONSTRATIONS:
✅ Prompt Chaining: News → Preprocess → Classify → Extract → Summarize
✅ Specialist Routing: Multi-expert analysis (3/3 specialists)
✅ Evaluator-Optimizer: Quality improved by 15.5%
```

## 🧠 Agent Learning

The agent continuously learns and improves:

```python
# View learning progress
learning_summary = orchestrator.get_agent_learning_summary()
print(f"Total analyses: {learning_summary['total_analyses']}")
print(f"Average quality: {learning_summary['average_quality_score']:.2f}")
print(f"Learning trend: {learning_summary['learning_trend']}")
```

## 🔧 Configuration

### Environment Variables
```bash
# Optional: News API key for enhanced news analysis
export NEWS_API_KEY="your_news_api_key"
```

### Configuration Options
```python
config = {
    'news_api_key': 'optional_news_api_key',
    'max_iterations': 3,           # Optimization iterations
    'quality_threshold': 0.8,      # Quality target
    'batch_size': 16,             # Processing batch size
    'max_length': 256             # Text processing length
}
```

## 📁 Project Structure

```
investment_research_agent/
├── core_agent.py              # Autonomous agent core
├── data_sources.py            # Data collection tools
├── workflow_patterns.py       # Advanced workflow patterns
├── main_orchestrator.py       # Main system orchestrator
├── demo.py                    # Demonstration script
├── requirements.txt           # Python dependencies
├── README.md                  # This documentation
└── agent_memory.db           # Agent learning database (created at runtime)
```

## 🎯 Key Features Demonstrated

### Autonomous Agent Functions (33.8%)
- ✅ **Plans Research Steps**: Creates comprehensive research plans
- ✅ **Uses Tools Dynamically**: Selects appropriate tools based on objectives
- ✅ **Self-Reflects**: Assesses and improves analysis quality
- ✅ **Learns Across Runs**: Stores and applies learning from past analyses

### Workflow Patterns (33.8%)
- ✅ **Prompt Chaining**: 5-step news processing pipeline
- ✅ **Routing**: Multi-specialist analysis system
- ✅ **Evaluator-Optimizer**: Quality-driven iterative improvement

### Technology Integration (33.4%)
- ✅ **Yahoo Finance**: Real-time market data
- ✅ **News Analysis**: Sentiment and theme extraction
- ✅ **Technical Analysis**: Multiple technical indicators
- ✅ **Fundamental Analysis**: Financial health metrics
- ✅ **Memory System**: SQLite-based learning storage

## 🔍 Advanced Features

### Research Plan Generation
```python
# Agent automatically creates research plans
plan = agent.create_research_plan(
    symbol="AAPL",
    objectives=["valuation analysis", "risk assessment"],
    context={"market_volatility": 0.25}
)
```

### Quality Assessment
```python
# Multi-dimensional quality evaluation
quality_score, feedback = agent.assess_quality(analysis, context)
# Returns scores for completeness, accuracy, relevance, actionability
```

### Memory and Learning
```python
# Agent stores and retrieves learning experiences
memories = agent.retrieve_memories("AAPL", analysis_type="comprehensive")
success_patterns = agent.get_success_patterns("technical_analysis")
```

## 🚨 Error Handling

The system includes comprehensive error handling:
- **Tool Failures**: Graceful degradation when tools fail
- **Data Issues**: Fallback data sources and synthetic data
- **Network Problems**: Retry logic and offline capabilities
- **Quality Issues**: Automatic optimization and improvement

## 📊 Performance Metrics

The agent tracks multiple performance metrics:
- **Execution Time**: Time taken for each analysis
- **Success Rates**: Tool and workflow success percentages
- **Quality Scores**: Multi-dimensional quality assessment
- **Learning Progress**: Improvement trends over time
- **Confidence Levels**: Confidence in analysis results

## 🔮 Future Enhancements

Potential improvements and extensions:
1. **Real-time Data Streams**: Live market data integration
2. **Advanced ML Models**: Deep learning for pattern recognition
3. **Multi-asset Analysis**: Portfolio-level analysis capabilities
4. **Risk Management**: Advanced risk modeling and hedging strategies
5. **Backtesting**: Historical performance validation
6. **API Integration**: RESTful API for external access

## 📝 License

This project is for educational and demonstration purposes. Please refer to individual component licenses for commercial use.

## 🤝 Contributing

This is a demonstration project showcasing agentic AI capabilities. The implementation focuses on architectural patterns and autonomous behaviors rather than production-ready financial analysis.

---

**Note**: This system is designed for educational purposes to demonstrate agentic AI capabilities. It should not be used for actual investment decisions without proper validation and risk management.
