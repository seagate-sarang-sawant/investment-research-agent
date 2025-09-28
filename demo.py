"""
Demo script for Autonomous Investment Research Agent
Tests all agentic capabilities and workflow patterns
"""

import sys
import os
import logging
from datetime import datetime

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main_orchestrator import InvestmentResearchOrchestrator

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def demo_autonomous_agent():
    """Demonstrate autonomous agent capabilities"""
    
    print("🤖 AUTONOMOUS INVESTMENT RESEARCH AGENT DEMO")
    print("=" * 60)
    
    # Configuration
    config = {
        'news_api_key': None,  # Will use fallback methods
        'max_iterations': 3,
        'quality_threshold': 0.7
    }
    
    # Initialize orchestrator
    print("Initializing Investment Research Orchestrator...")
    orchestrator = InvestmentResearchOrchestrator(config)
    print("✅ Orchestrator initialized successfully")
    
    # Test symbols
    test_symbols = ["AAPL", "MSFT"]
    
    for symbol in test_symbols:
        print(f"\n{'='*60}")
        print(f"🔍 RESEARCHING: {symbol}")
        print(f"{'='*60}")
        
        # Define research objectives
        objectives = [
            f"Analyze {symbol} investment potential and valuation",
            f"Assess {symbol} technical momentum and entry points",
            f"Evaluate {symbol} news sentiment and market positioning",
            f"Provide investment recommendation with risk assessment"
        ]
        
        print(f"📋 Research Objectives:")
        for i, obj in enumerate(objectives, 1):
            print(f"   {i}. {obj}")
        
        try:
            # Execute autonomous research
            print(f"\n🚀 Starting autonomous research...")
            start_time = datetime.now()
            
            results = orchestrator.research_stock(
                symbol=symbol,
                objectives=objectives,
                use_prompt_chaining=True,
                use_routing=True,
                use_optimization=True
            )
            
            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds()
            
            # Display results
            print(f"\n📊 RESEARCH RESULTS FOR {symbol}")
            print(f"⏱️  Execution time: {execution_time:.1f} seconds")
            
            if 'error' not in results:
                # Execution summary
                exec_summary = results.get('execution_summary', {})
                print(f"✅ Status: SUCCESS")
                print(f"🔧 Workflows executed: {exec_summary.get('total_workflows', 0)}")
                print(f"📈 Success rate: {exec_summary.get('successful_workflows', 0)}/{exec_summary.get('total_workflows', 0)}")
                print(f"🎯 Overall confidence: {exec_summary.get('overall_confidence', 0):.1%}")
                
                # Key achievements
                achievements = exec_summary.get('key_achievements', [])
                if achievements:
                    print(f"🏆 Key achievements:")
                    for achievement in achievements:
                        print(f"   • {achievement}")
                
                # Final analysis highlights
                final_analysis = results.get('final_analysis', {})
                
                # Executive summary
                exec_summary_text = final_analysis.get('executive_summary', '')
                if exec_summary_text:
                    print(f"\n📝 Executive Summary:")
                    print(f"   {exec_summary_text}")
                
                # Key insights
                key_insights = final_analysis.get('key_insights', [])
                if key_insights:
                    print(f"\n💡 Key Insights:")
                    for i, insight in enumerate(key_insights[:5], 1):
                        print(f"   {i}. {insight}")
                
                # Recommendations
                recommendations = final_analysis.get('recommendations', [])
                if recommendations:
                    print(f"\n🎯 Recommendations:")
                    for i, rec in enumerate(recommendations[:3], 1):
                        print(f"   {i}. {rec}")
                
                # Risk assessment
                risk_assessment = final_analysis.get('risk_assessment', {})
                if risk_assessment:
                    risk_level = risk_assessment.get('risk_level', 'unknown')
                    print(f"\n⚠️  Risk Assessment: {risk_level.upper()}")
                    
                    key_risks = risk_assessment.get('key_risks', [])
                    if key_risks:
                        print(f"   Key risks:")
                        for risk in key_risks[:3]:
                            print(f"   • {risk}")
                
                # Opportunities
                opportunities = final_analysis.get('opportunities', [])
                if opportunities:
                    print(f"\n🌟 Opportunities:")
                    for i, opp in enumerate(opportunities[:3], 1):
                        print(f"   {i}. {opp}")
                
                # Workflow pattern demonstrations
                print(f"\n🔄 WORKFLOW PATTERN DEMONSTRATIONS:")
                
                workflow_results = results.get('workflow_results', {})
                
                # Prompt Chaining
                if 'prompt_chaining' in workflow_results:
                    chain_result = workflow_results['prompt_chaining']
                    if chain_result.get('status') == 'success':
                        print(f"   ✅ Prompt Chaining: News → Preprocess → Classify → Extract → Summarize")
                        processing_summary = chain_result.get('processing_summary', {})
                        print(f"      • Steps completed: {processing_summary.get('successful_steps', 0)}/{processing_summary.get('total_steps', 0)}")
                        print(f"      • Processing time: {processing_summary.get('total_processing_time', 0):.1f}s")
                    else:
                        print(f"   ❌ Prompt Chaining: Failed")
                
                # Specialist Routing
                if 'specialist_routing' in workflow_results:
                    routing_result = workflow_results['specialist_routing']
                    if routing_result.get('status') == 'success':
                        print(f"   ✅ Specialist Routing: Multi-expert analysis")
                        routing_summary = routing_result.get('routing_summary', {})
                        specialists = routing_summary.get('specialists_used', [])
                        print(f"      • Specialists engaged: {', '.join(specialists)}")
                        print(f"      • Success rate: {routing_summary.get('successful_analyses', 0)}/{routing_summary.get('total_specialists', 0)}")
                    else:
                        print(f"   ❌ Specialist Routing: Failed")
                
                # Evaluator-Optimizer
                if 'optimization' in workflow_results:
                    opt_result = workflow_results['optimization']
                    if 'final_evaluation' in opt_result:
                        final_eval = opt_result['final_evaluation']
                        improvement = opt_result.get('improvement_achieved', 0)
                        iterations = opt_result.get('iterations_performed', 0)
                        print(f"   ✅ Evaluator-Optimizer: Quality assessment and refinement")
                        print(f"      • Final quality score: {final_eval.get('overall_score', 0):.2f}")
                        print(f"      • Quality improvement: {improvement:+.2f}")
                        print(f"      • Optimization iterations: {iterations}")
                    else:
                        print(f"   ❌ Evaluator-Optimizer: Failed")
                
                # Save report
                report_path = orchestrator.save_research_report(results)
                if report_path:
                    print(f"\n💾 Research report saved: {report_path}")
                
            else:
                print(f"❌ Status: ERROR")
                print(f"   Error: {results['error']}")
        
        except Exception as e:
            print(f"❌ CRITICAL ERROR: {str(e)}")
            logger.error(f"Demo failed for {symbol}: {e}", exc_info=True)
    
    # Agent learning summary
    print(f"\n{'='*60}")
    print(f"🧠 AGENT LEARNING SUMMARY")
    print(f"{'='*60}")
    
    try:
        learning_summary = orchestrator.get_agent_learning_summary()
        print(f"📚 Total analyses performed: {learning_summary.get('total_analyses', 0)}")
        print(f"📊 Average quality score: {learning_summary.get('average_quality_score', 0):.2f}")
        print(f"📈 Learning trend: {learning_summary.get('learning_trend', 'unknown').upper()}")
        
        # Most successful patterns
        successful_patterns = learning_summary.get('most_successful_patterns', [])
        if successful_patterns:
            print(f"🏆 Most successful patterns:")
            for pattern, count in successful_patterns:
                print(f"   • {pattern}: {count} times")
        
        # Symbols analyzed
        symbols_analyzed = learning_summary.get('symbols_analyzed', [])
        if symbols_analyzed:
            print(f"📈 Symbols analyzed: {', '.join(symbols_analyzed)}")
    
    except Exception as e:
        print(f"❌ Could not retrieve learning summary: {e}")
    
    print(f"\n{'='*60}")
    print(f"✅ DEMO COMPLETED SUCCESSFULLY")
    print(f"{'='*60}")
    
    print(f"\n🎯 AGENTIC AI CAPABILITIES DEMONSTRATED:")
    print(f"   ✅ Autonomous Planning: Agent creates research plans based on objectives")
    print(f"   ✅ Dynamic Tool Usage: Agent selects and uses appropriate tools")
    print(f"   ✅ Self-Reflection: Agent assesses quality of its own output")
    print(f"   ✅ Learning: Agent learns from each analysis to improve future performance")
    print(f"   ✅ Prompt Chaining: News → Preprocess → Classify → Extract → Summarize")
    print(f"   ✅ Specialist Routing: Routes analysis to appropriate experts")
    print(f"   ✅ Evaluator-Optimizer: Generates → Evaluates → Refines analysis")
    
    print(f"\n📊 TECHNOLOGY STACK UTILIZED:")
    print(f"   • Yahoo Finance API for market data")
    print(f"   • News analysis with sentiment processing")
    print(f"   • Technical analysis with multiple indicators")
    print(f"   • Fundamental analysis with financial metrics")
    print(f"   • SQLite database for agent memory")
    print(f"   • Multi-pattern workflow orchestration")

def test_individual_components():
    """Test individual components separately"""
    
    print(f"\n{'='*60}")
    print(f"🔧 COMPONENT TESTING")
    print(f"{'='*60}")
    
    # Test data sources
    print(f"\n📊 Testing Data Sources...")
    
    try:
        from data_sources import YahooFinanceTool, NewsAnalyzerTool, TechnicalAnalyzerTool
        
        # Test Yahoo Finance
        yahoo_tool = YahooFinanceTool()
        result = yahoo_tool.execute('AAPL', ['price', 'info'])
        if result.get('status') == 'success':
            print(f"   ✅ Yahoo Finance: Successfully retrieved data for AAPL")
        else:
            print(f"   ❌ Yahoo Finance: {result.get('error', 'Unknown error')}")
        
        # Test News Analyzer
        news_tool = NewsAnalyzerTool()
        result = news_tool.execute('AAPL', lookback_days=7, max_articles=5)
        if result.get('status') == 'success':
            print(f"   ✅ News Analyzer: Successfully analyzed news for AAPL")
        else:
            print(f"   ❌ News Analyzer: {result.get('error', 'Unknown error')}")
        
        # Test Technical Analyzer
        tech_tool = TechnicalAnalyzerTool()
        result = tech_tool.execute('AAPL', ['RSI', 'MACD'])
        if result.get('status') == 'success':
            print(f"   ✅ Technical Analyzer: Successfully analyzed AAPL")
        else:
            print(f"   ❌ Technical Analyzer: {result.get('error', 'Unknown error')}")
    
    except Exception as e:
        print(f"   ❌ Component testing failed: {e}")
    
    # Test workflow patterns
    print(f"\n🔄 Testing Workflow Patterns...")
    
    try:
        from workflow_patterns import PromptChainProcessor, SpecialistRouter, EvaluatorOptimizer
        
        # Test Prompt Chain
        chain_processor = PromptChainProcessor()
        sample_news = [
            {
                'title': 'Apple Reports Strong Quarterly Earnings',
                'description': 'Apple Inc. reported better than expected earnings for the quarter.',
                'source': 'Financial News',
                'published_at': '2024-01-15T10:00:00Z'
            }
        ]
        
        result = chain_processor.execute_chain('AAPL', sample_news)
        if result.get('status') == 'success':
            print(f"   ✅ Prompt Chain: Successfully processed news through 5-step chain")
        else:
            print(f"   ❌ Prompt Chain: {result.get('error', 'Unknown error')}")
        
        # Test Specialist Router
        router = SpecialistRouter()
        from workflow_patterns import EarningsSpecialist, NewsSpecialist
        
        router.register_specialist('earnings', EarningsSpecialist(), {
            'analysis_types': ['earnings'],
            'keywords': ['earnings', 'revenue']
        })
        
        request = {'type': 'earnings', 'symbol': 'AAPL'}
        result = router.route_analysis('AAPL', request)
        if result.get('status') == 'success':
            print(f"   ✅ Specialist Router: Successfully routed analysis to specialists")
        else:
            print(f"   ❌ Specialist Router: {result.get('error', 'Unknown error')}")
        
        # Test Evaluator-Optimizer
        evaluator = EvaluatorOptimizer()
        sample_analysis = {
            'summary': 'Test analysis',
            'recommendations': ['Buy', 'Hold'],
            'risks': ['Market risk']
        }
        
        result = evaluator.evaluate_and_optimize(
            sample_analysis, 
            {'objectives': ['investment analysis']},
            max_iterations=1
        )
        if 'optimized_analysis' in result:
            print(f"   ✅ Evaluator-Optimizer: Successfully optimized analysis")
        else:
            print(f"   ❌ Evaluator-Optimizer: Optimization failed")
    
    except Exception as e:
        print(f"   ❌ Workflow pattern testing failed: {e}")

if __name__ == "__main__":
    try:
        # Run main demo
        demo_autonomous_agent()
        
        # Run component tests
        test_individual_components()
        
        print(f"\n🎉 ALL TESTS COMPLETED!")
        
    except KeyboardInterrupt:
        print(f"\n⏹️  Demo interrupted by user")
    except Exception as e:
        print(f"\n💥 DEMO FAILED: {e}")
        logger.error(f"Demo failed: {e}", exc_info=True)