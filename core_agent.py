"""
Autonomous Investment Research Agent
Core agent with planning, tool usage, self-reflection, and learning capabilities
"""

import json
import sqlite3
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from abc import ABC, abstractmethod
import os
from pathlib import Path

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ResearchPlan:
    """Represents a research plan for a stock symbol"""
    symbol: str
    objectives: List[str]
    steps: List[Dict[str, Any]]
    priority: int
    estimated_time: int  # in minutes
    created_at: datetime
    status: str = "pending"

@dataclass
class AgentMemory:
    """Represents agent memory for learning across runs"""
    symbol: str
    analysis_type: str
    insights: List[str]
    quality_score: float
    feedback: str
    timestamp: datetime
    success_patterns: List[str]
    failure_patterns: List[str]

class Tool(ABC):
    """Abstract base class for agent tools"""
    
    @abstractmethod
    def execute(self, **kwargs) -> Dict[str, Any]:
        pass
    
    @abstractmethod
    def get_description(self) -> str:
        pass

class MemoryManager:
    """Manages agent memory and learning"""
    
    def __init__(self, db_path: str = "agent_memory.db"):
        self.db_path = db_path
        self._init_database()
    
    def _init_database(self):
        """Initialize the memory database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create memories table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT,
                analysis_type TEXT,
                insights TEXT,
                quality_score REAL,
                feedback TEXT,
                timestamp TEXT,
                success_patterns TEXT,
                failure_patterns TEXT
            )
        ''')
        
        # Create research plans table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS research_plans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT,
                objectives TEXT,
                steps TEXT,
                priority INTEGER,
                estimated_time INTEGER,
                created_at TEXT,
                status TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def store_memory(self, memory: AgentMemory):
        """Store a memory in the database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO memories 
            (symbol, analysis_type, insights, quality_score, feedback, timestamp, success_patterns, failure_patterns)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            memory.symbol,
            memory.analysis_type,
            json.dumps(memory.insights),
            memory.quality_score,
            memory.feedback,
            memory.timestamp.isoformat(),
            json.dumps(memory.success_patterns),
            json.dumps(memory.failure_patterns)
        ))
        
        conn.commit()
        conn.close()
    
    def retrieve_memories(self, symbol: str, analysis_type: str = None, limit: int = 10) -> List[AgentMemory]:
        """Retrieve relevant memories"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        if analysis_type:
            cursor.execute('''
                SELECT * FROM memories 
                WHERE symbol = ? AND analysis_type = ?
                ORDER BY timestamp DESC LIMIT ?
            ''', (symbol, analysis_type, limit))
        else:
            cursor.execute('''
                SELECT * FROM memories 
                WHERE symbol = ?
                ORDER BY timestamp DESC LIMIT ?
            ''', (symbol, limit))
        
        rows = cursor.fetchall()
        conn.close()
        
        memories = []
        for row in rows:
            memory = AgentMemory(
                symbol=row[1],
                analysis_type=row[2],
                insights=json.loads(row[3]),
                quality_score=row[4],
                feedback=row[5],
                timestamp=datetime.fromisoformat(row[6]),
                success_patterns=json.loads(row[7]),
                failure_patterns=json.loads(row[8])
            )
            memories.append(memory)
        
        return memories
    
    def get_success_patterns(self, analysis_type: str) -> List[str]:
        """Get successful patterns for a specific analysis type"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT success_patterns FROM memories 
            WHERE analysis_type = ? AND quality_score > 0.7
            ORDER BY quality_score DESC LIMIT 20
        ''', (analysis_type,))
        
        rows = cursor.fetchall()
        conn.close()
        
        patterns = []
        for row in rows:
            patterns.extend(json.loads(row[0]))
        
        return list(set(patterns))  # Remove duplicates

class SelfReflection:
    """Handles agent self-reflection and quality assessment"""
    
    def __init__(self):
        self.quality_criteria = {
            'completeness': 0.25,
            'accuracy': 0.30,
            'relevance': 0.25,
            'actionability': 0.20
        }
    
    def assess_quality(self, analysis: Dict[str, Any], context: Dict[str, Any]) -> Tuple[float, str]:
        """Assess the quality of an analysis"""
        scores = {}
        feedback = []
        
        # Completeness check
        required_sections = ['summary', 'key_metrics', 'risks', 'opportunities']
        completeness = sum(1 for section in required_sections if section in analysis) / len(required_sections)
        scores['completeness'] = completeness
        
        if completeness < 0.8:
            feedback.append("Analysis missing key sections")
        
        # Accuracy check (based on data consistency)
        accuracy = self._check_data_consistency(analysis)
        scores['accuracy'] = accuracy
        
        if accuracy < 0.7:
            feedback.append("Data inconsistencies detected")
        
        # Relevance check
        relevance = self._check_relevance(analysis, context)
        scores['relevance'] = relevance
        
        if relevance < 0.6:
            feedback.append("Analysis lacks focus on key objectives")
        
        # Actionability check
        actionability = self._check_actionability(analysis)
        scores['actionability'] = actionability
        
        if actionability < 0.5:
            feedback.append("Analysis lacks clear actionable insights")
        
        # Calculate weighted score
        total_score = sum(scores[criterion] * weight 
                         for criterion, weight in self.quality_criteria.items())
        
        feedback_text = "; ".join(feedback) if feedback else "Analysis meets quality standards"
        
        return total_score, feedback_text
    
    def _check_data_consistency(self, analysis: Dict[str, Any]) -> float:
        """Check for data consistency in the analysis"""
        # Simple consistency checks
        consistency_score = 1.0
        
        # Check if numerical data makes sense
        if 'key_metrics' in analysis:
            metrics = analysis['key_metrics']
            if isinstance(metrics, dict):
                # Check for reasonable values
                for key, value in metrics.items():
                    if isinstance(value, (int, float)):
                        if value < 0 and key in ['market_cap', 'revenue', 'volume']:
                            consistency_score -= 0.2
        
        return max(0.0, consistency_score)
    
    def _check_relevance(self, analysis: Dict[str, Any], context: Dict[str, Any]) -> float:
        """Check relevance to research objectives"""
        if 'objectives' not in context:
            return 0.8  # Default score if no objectives specified
        
        objectives = context['objectives']
        analysis_text = json.dumps(analysis).lower()
        
        relevant_keywords = 0
        total_keywords = 0
        
        for objective in objectives:
            keywords = objective.lower().split()
            for keyword in keywords:
                total_keywords += 1
                if keyword in analysis_text:
                    relevant_keywords += 1
        
        return relevant_keywords / total_keywords if total_keywords > 0 else 0.5
    
    def _check_actionability(self, analysis: Dict[str, Any]) -> float:
        """Check if analysis provides actionable insights"""
        actionable_keywords = [
            'recommend', 'suggest', 'should', 'consider', 'opportunity',
            'risk', 'buy', 'sell', 'hold', 'target', 'outlook'
        ]
        
        analysis_text = json.dumps(analysis).lower()
        found_keywords = sum(1 for keyword in actionable_keywords if keyword in analysis_text)
        
        return min(1.0, found_keywords / 5)  # Normalize to max 1.0

class ResearchPlanner:
    """Plans research steps for given objectives"""
    
    def __init__(self, memory_manager: MemoryManager):
        self.memory_manager = memory_manager
        self.tool_registry = {}
    
    def register_tool(self, name: str, tool: Tool):
        """Register a tool for use in research plans"""
        self.tool_registry[name] = tool
    
    def create_research_plan(self, symbol: str, objectives: List[str], 
                           context: Dict[str, Any] = None) -> ResearchPlan:
        """Create a comprehensive research plan"""
        
        # Retrieve past experiences
        memories = self.memory_manager.retrieve_memories(symbol, limit=5)
        success_patterns = self.memory_manager.get_success_patterns("comprehensive")
        
        # Determine research steps based on objectives and past experience
        steps = self._generate_research_steps(objectives, memories, success_patterns)
        
        # Prioritize based on objectives and market conditions
        priority = self._calculate_priority(symbol, objectives, context)
        
        # Estimate time based on complexity
        estimated_time = self._estimate_time(steps)
        
        plan = ResearchPlan(
            symbol=symbol,
            objectives=objectives,
            steps=steps,
            priority=priority,
            estimated_time=estimated_time,
            created_at=datetime.now()
        )
        
        # Store the plan
        self._store_plan(plan)
        
        return plan
    
    def _generate_research_steps(self, objectives: List[str], memories: List[AgentMemory], 
                               success_patterns: List[str]) -> List[Dict[str, Any]]:
        """Generate research steps based on objectives and past experience"""
        
        steps = []
        
        # Always start with basic data collection
        steps.append({
            'name': 'collect_basic_data',
            'tool': 'yahoo_finance',
            'params': {'data_types': ['price', 'volume', 'financials']},
            'description': 'Collect basic stock data and financials'
        })
        
        # Add news analysis if mentioned in objectives
        if any('news' in obj.lower() or 'sentiment' in obj.lower() for obj in objectives):
            steps.append({
                'name': 'analyze_news',
                'tool': 'news_analyzer',
                'params': {'lookback_days': 30},
                'description': 'Analyze recent news and sentiment'
            })
        
        # Add technical analysis if mentioned
        if any('technical' in obj.lower() or 'chart' in obj.lower() for obj in objectives):
            steps.append({
                'name': 'technical_analysis',
                'tool': 'technical_analyzer',
                'params': {'indicators': ['RSI', 'MACD', 'SMA']},
                'description': 'Perform technical analysis'
            })
        
        # Add fundamental analysis
        if any('fundamental' in obj.lower() or 'valuation' in obj.lower() for obj in objectives):
            steps.append({
                'name': 'fundamental_analysis',
                'tool': 'fundamental_analyzer',
                'params': {'metrics': ['PE', 'PEG', 'ROE', 'Debt_to_Equity']},
                'description': 'Analyze fundamental metrics'
            })
        
        # Add peer comparison if requested
        if any('peer' in obj.lower() or 'competitor' in obj.lower() for obj in objectives):
            steps.append({
                'name': 'peer_comparison',
                'tool': 'peer_analyzer',
                'params': {'comparison_metrics': ['valuation', 'growth', 'profitability']},
                'description': 'Compare with industry peers'
            })
        
        # Apply success patterns from memory
        for pattern in success_patterns:
            if pattern not in [step['name'] for step in steps]:
                if 'earnings' in pattern:
                    steps.append({
                        'name': 'earnings_analysis',
                        'tool': 'earnings_analyzer',
                        'params': {'quarters': 4},
                        'description': 'Analyze earnings trends and forecasts'
                    })
        
        # Always end with synthesis
        steps.append({
            'name': 'synthesize_analysis',
            'tool': 'synthesizer',
            'params': {'include_recommendation': True},
            'description': 'Synthesize all analyses into final report'
        })
        
        return steps
    
    def _calculate_priority(self, symbol: str, objectives: List[str], 
                          context: Dict[str, Any] = None) -> int:
        """Calculate research priority (1-10, 10 being highest)"""
        priority = 5  # Base priority
        
        # Increase priority for urgent keywords
        urgent_keywords = ['earnings', 'announcement', 'merger', 'acquisition', 'crisis']
        for obj in objectives:
            if any(keyword in obj.lower() for keyword in urgent_keywords):
                priority += 2
                break
        
        # Increase priority based on market volatility (if available in context)
        if context and 'market_volatility' in context:
            if context['market_volatility'] > 0.3:  # High volatility
                priority += 1
        
        return min(10, priority)
    
    def _estimate_time(self, steps: List[Dict[str, Any]]) -> int:
        """Estimate time required for research plan in minutes"""
        time_estimates = {
            'collect_basic_data': 5,
            'analyze_news': 15,
            'technical_analysis': 10,
            'fundamental_analysis': 20,
            'peer_comparison': 15,
            'earnings_analysis': 12,
            'synthesize_analysis': 10
        }
        
        total_time = sum(time_estimates.get(step['name'], 10) for step in steps)
        return total_time
    
    def _store_plan(self, plan: ResearchPlan):
        """Store research plan in database"""
        conn = sqlite3.connect(self.memory_manager.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO research_plans 
            (symbol, objectives, steps, priority, estimated_time, created_at, status)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            plan.symbol,
            json.dumps(plan.objectives),
            json.dumps(plan.steps),
            plan.priority,
            plan.estimated_time,
            plan.created_at.isoformat(),
            plan.status
        ))
        
        conn.commit()
        conn.close()

class AutonomousInvestmentAgent:
    """Main autonomous investment research agent"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.memory_manager = MemoryManager()
        self.planner = ResearchPlanner(self.memory_manager)
        self.reflection = SelfReflection()
        self.tools = {}
        self.current_plan = None
        self.execution_history = []
        
        logger.info("Autonomous Investment Agent initialized")
    
    def register_tool(self, name: str, tool: Tool):
        """Register a tool for the agent to use"""
        self.tools[name] = tool
        self.planner.register_tool(name, tool)
        logger.info(f"Registered tool: {name}")
    
    def research_stock(self, symbol: str, objectives: List[str], 
                      context: Dict[str, Any] = None) -> Dict[str, Any]:
        """Main method to research a stock autonomously"""
        
        logger.info(f"Starting autonomous research for {symbol}")
        logger.info(f"Objectives: {objectives}")
        
        # Step 1: Plan the research
        self.current_plan = self.planner.create_research_plan(symbol, objectives, context)
        logger.info(f"Created research plan with {len(self.current_plan.steps)} steps")
        
        # Step 2: Execute the plan
        results = self._execute_plan(self.current_plan)
        
        # Step 3: Self-reflect on the results
        quality_score, feedback = self.reflection.assess_quality(results, {
            'objectives': objectives,
            'symbol': symbol
        })
        
        logger.info(f"Analysis quality score: {quality_score:.2f}")
        logger.info(f"Feedback: {feedback}")
        
        # Step 4: Learn from this execution
        self._learn_from_execution(symbol, results, quality_score, feedback)
        
        # Step 5: Optimize if quality is below threshold
        if quality_score < 0.7:
            logger.info("Quality below threshold, attempting optimization")
            results = self._optimize_analysis(results, feedback, objectives)
            
            # Re-assess after optimization
            quality_score, feedback = self.reflection.assess_quality(results, {
                'objectives': objectives,
                'symbol': symbol
            })
            logger.info(f"Optimized quality score: {quality_score:.2f}")
        
        # Add metadata to results
        results['meta'] = {
            'symbol': symbol,
            'objectives': objectives,
            'quality_score': quality_score,
            'feedback': feedback,
            'execution_time': self.current_plan.estimated_time,
            'timestamp': datetime.now().isoformat()
        }
        
        return results
    
    def _execute_plan(self, plan: ResearchPlan) -> Dict[str, Any]:
        """Execute the research plan step by step"""
        
        results = {
            'symbol': plan.symbol,
            'analysis_components': {},
            'execution_log': []
        }
        
        for i, step in enumerate(plan.steps):
            logger.info(f"Executing step {i+1}/{len(plan.steps)}: {step['name']}")
            
            try:
                # Get the tool
                tool_name = step['tool']
                if tool_name not in self.tools:
                    logger.warning(f"Tool {tool_name} not available, skipping step")
                    continue
                
                tool = self.tools[tool_name]
                
                # Execute the tool with parameters
                step_params = step.get('params', {})
                step_params['symbol'] = plan.symbol  # Always include symbol
                
                step_result = tool.execute(**step_params)
                
                # Store the result
                results['analysis_components'][step['name']] = step_result
                results['execution_log'].append({
                    'step': step['name'],
                    'status': 'success',
                    'timestamp': datetime.now().isoformat()
                })
                
                logger.info(f"Step {step['name']} completed successfully")
                
            except Exception as e:
                logger.error(f"Error executing step {step['name']}: {str(e)}")
                results['execution_log'].append({
                    'step': step['name'],
                    'status': 'error',
                    'error': str(e),
                    'timestamp': datetime.now().isoformat()
                })
        
        return results
    
    def _learn_from_execution(self, symbol: str, results: Dict[str, Any], 
                            quality_score: float, feedback: str):
        """Learn from the execution to improve future performance"""
        
        # Extract insights from successful components
        insights = []
        success_patterns = []
        failure_patterns = []
        
        for component_name, component_result in results.get('analysis_components', {}).items():
            if isinstance(component_result, dict) and component_result.get('status') == 'success':
                success_patterns.append(component_name)
                if 'insights' in component_result:
                    insights.extend(component_result['insights'])
        
        # Identify failure patterns
        for log_entry in results.get('execution_log', []):
            if log_entry['status'] == 'error':
                failure_patterns.append(log_entry['step'])
        
        # Create memory
        memory = AgentMemory(
            symbol=symbol,
            analysis_type='comprehensive',
            insights=insights,
            quality_score=quality_score,
            feedback=feedback,
            timestamp=datetime.now(),
            success_patterns=success_patterns,
            failure_patterns=failure_patterns
        )
        
        # Store the memory
        self.memory_manager.store_memory(memory)
        logger.info("Learning experience stored in memory")
    
    def _optimize_analysis(self, results: Dict[str, Any], feedback: str, 
                         objectives: List[str]) -> Dict[str, Any]:
        """Optimize analysis based on feedback"""
        
        logger.info("Optimizing analysis based on feedback")
        
        # Simple optimization strategies
        optimized_results = results.copy()
        
        # If missing key sections, try to generate them
        if "missing key sections" in feedback.lower():
            if 'summary' not in results:
                optimized_results['summary'] = self._generate_summary(results)
            
            if 'risks' not in results:
                optimized_results['risks'] = self._identify_risks(results)
            
            if 'opportunities' not in results:
                optimized_results['opportunities'] = self._identify_opportunities(results)
        
        # If lacking actionable insights, enhance recommendations
        if "lacks clear actionable insights" in feedback.lower():
            optimized_results['recommendations'] = self._generate_recommendations(results, objectives)
        
        return optimized_results
    
    def _generate_summary(self, results: Dict[str, Any]) -> str:
        """Generate a summary from available analysis components"""
        components = results.get('analysis_components', {})
        
        summary_parts = []
        
        if 'collect_basic_data' in components:
            summary_parts.append("Basic financial data collected and analyzed.")
        
        if 'analyze_news' in components:
            summary_parts.append("Recent news sentiment analyzed.")
        
        if 'technical_analysis' in components:
            summary_parts.append("Technical indicators evaluated.")
        
        if 'fundamental_analysis' in components:
            summary_parts.append("Fundamental metrics assessed.")
        
        return " ".join(summary_parts) if summary_parts else "Comprehensive analysis completed."
    
    def _identify_risks(self, results: Dict[str, Any]) -> List[str]:
        """Identify potential risks from analysis components"""
        risks = []
        
        components = results.get('analysis_components', {})
        
        # Generic risk identification
        if 'technical_analysis' in components:
            risks.append("Technical indicators may signal potential volatility")
        
        if 'fundamental_analysis' in components:
            risks.append("Fundamental metrics require careful monitoring")
        
        risks.append("Market conditions may impact performance")
        risks.append("Company-specific events could affect stock price")
        
        return risks
    
    def _identify_opportunities(self, results: Dict[str, Any]) -> List[str]:
        """Identify potential opportunities from analysis components"""
        opportunities = []
        
        components = results.get('analysis_components', {})
        
        # Generic opportunity identification
        if 'fundamental_analysis' in components:
            opportunities.append("Strong fundamentals may support growth")
        
        if 'peer_comparison' in components:
            opportunities.append("Competitive positioning analysis reveals potential")
        
        opportunities.append("Market trends may create favorable conditions")
        opportunities.append("Strategic initiatives could drive value creation")
        
        return opportunities
    
    def _generate_recommendations(self, results: Dict[str, Any], 
                                objectives: List[str]) -> List[str]:
        """Generate actionable recommendations"""
        recommendations = []
        
        # Based on objectives
        for objective in objectives:
            if 'buy' in objective.lower() or 'investment' in objective.lower():
                recommendations.append("Consider position sizing based on risk tolerance")
            
            if 'sell' in objective.lower():
                recommendations.append("Evaluate exit strategy and timing")
            
            if 'hold' in objective.lower():
                recommendations.append("Monitor key metrics for position maintenance")
        
        # Generic recommendations
        recommendations.extend([
            "Diversify portfolio to manage risk",
            "Set stop-loss levels based on volatility",
            "Monitor earnings announcements and guidance",
            "Review position regularly based on market conditions"
        ])
        
        return recommendations
    
    def get_learning_summary(self, symbol: str = None) -> Dict[str, Any]:
        """Get a summary of what the agent has learned"""
        
        if symbol:
            memories = self.memory_manager.retrieve_memories(symbol, limit=20)
        else:
            # Get all memories (simplified query)
            conn = sqlite3.connect(self.memory_manager.db_path)
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM memories ORDER BY timestamp DESC LIMIT 50')
            rows = cursor.fetchall()
            conn.close()
            
            memories = []
            for row in rows:
                memory = AgentMemory(
                    symbol=row[1],
                    analysis_type=row[2],
                    insights=json.loads(row[3]),
                    quality_score=row[4],
                    feedback=row[5],
                    timestamp=datetime.fromisoformat(row[6]),
                    success_patterns=json.loads(row[7]),
                    failure_patterns=json.loads(row[8])
                )
                memories.append(memory)
        
        # Analyze learning patterns
        avg_quality = sum(m.quality_score for m in memories) / len(memories) if memories else 0
        
        all_success_patterns = []
        all_failure_patterns = []
        
        for memory in memories:
            all_success_patterns.extend(memory.success_patterns)
            all_failure_patterns.extend(memory.failure_patterns)
        
        # Count patterns
        from collections import Counter
        success_counts = Counter(all_success_patterns)
        failure_counts = Counter(all_failure_patterns)
        
        return {
            'total_analyses': len(memories),
            'average_quality_score': avg_quality,
            'most_successful_patterns': success_counts.most_common(5),
            'most_common_failures': failure_counts.most_common(5),
            'symbols_analyzed': list(set(m.symbol for m in memories)),
            'learning_trend': 'improving' if len(memories) > 5 and 
                           sum(m.quality_score for m in memories[-5:]) / 5 > avg_quality 
                           else 'stable'
        }