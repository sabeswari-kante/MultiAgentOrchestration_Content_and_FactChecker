# Multiagents: Technical Report

## Overview of Multiagent Systems

### Key Characteristics and Advantages
- The energy required to switch to a new search engine is low [paulgraham_htgsi_chunk_110 | paulgraham_htgsi_chunk_052].
- Search engines are better than enterprise software because switching costs are low [paulgraham_htgsi_chunk_110 | paulgraham_htgsi_chunk_052].
- It gets harder to switch careers as you get older [paulgraham_htgsi_chunk_110 | paulgraham_htgsi_chunk_052].
- The space of ideas does not have dangerous local maxima [paulgraham_htgsi_chunk_110 | paulgraham_htgsi_chunk_052].
- The space of careers has high walls between most paths people take through life [paulgraham_htgsi_chunk_110 | paulgraham_htgsi_chunk_052].
- The older you get, the higher the walls between career paths become [paulgraham_htgsi_chunk_110 | paulgraham_htgsi_chunk_052].

### Historical Context and Market Dynamics
- The web was going to be a big deal in 1995 [paulgraham_htgsi_chunk_110 | paulgraham_htgsi_chunk_052].
- Few non-programmers grasped that the web would be a big deal in 1995 [paulgraham_htgsi_chunk_110 | paulgraham_htgsi_chunk_052].
- Programmers had seen what GUIs had done for desktop computers by 1995 [paulgraham_htgsi_chunk_110 | paulgraham_htgsi_chunk_052].
- A crowded market is a good sign because it indicates both demand and that existing solutions are inadequate [paulgraham_htgsi_chunk_090].
- A startup cannot succeed in a market that is obviously big and has no competitors [paulgraham_htgsi_chunk_090].
- A successful startup either enters a market with existing competitors using a secret weapon (e.g., Google) or enters a market that appears small but turns out to be big (e.g., Microsoft) [paulgraham_htgsi_chunk_090].

## Startup Strategies and Early-Stage Execution

### Scalability and User Acquisition
- Recruiting users manually and providing an overwhelmingly good experience is a typical component of early-stage startups [paulgraham_dttds_chunk_030 | paulgraham_dttds_chunk_067].
- Treating startups as vectors reminds founders they need to work hard in two dimensions [paulgraham_dttds_chunk_030 | paulgraham_dttds_chunk_067].
- The unscalable things founders do to get started can permanently change the company for the better [paulgraham_dttds_chunk_030 | paulgraham_dttds_chunk_067].
- Being aggressive about user acquisition when small likely leads to continued aggressiveness when the company is large [paulgraham_dttds_chunk_030 | paulgraham_dttds_chunk_067].
- Manufacturing hardware or using software on users' behalf when starting a company can teach lessons that wouldn't be learned otherwise [paulgraham_dttds_chunk_030 | paulgraham_dttds_chunk_067].
- Working hard is emphasized as a critical factor for startup success [paulgraham_dttds_chunk_030 | paulgraham_dttds_chunk_067].

### Early Adopters and User Identification
- Friends are not early adopters [paulgraham_dttds_chunk_056 | paulgraham_dttds_chunk_019].
- Among companies, the best early adopters are usually other startups [paulgraham_dttds_chunk_056 | paulgraham_dttds_chunk_019].
- Startups are more open to new things both by nature and because they haven't made all their choices yet [paulgraham_dttds_chunk_056 | paulgraham_dttds_chunk_019].
- When startups succeed they grow fast [paulgraham_dttds_chunk_056 | paulgraham_dttds_chunk_019].
- The YC model's large size provided an instant market of hundreds of other startups for B2B startups [paulgraham_dttds_chunk_056 | paulgraham_dttds_chunk_019].
- Meraki is an example of a hardware startup that used the "pulling a Meraki" variant of doing things that don't scale [paulgraham_dttds_chunk_056 | paulgraham_dttds_chunk_019].
- Meraki's founders were Robert Morris's grad students [paulgraham_dttds_chunk_056 | paulgraham_dttds_chunk_019].
- Paul Graham suggests that building something to solve your own problems makes it easier to find initial users because you only need to locate your peers [paulgraham_dttds_chunk_008].
- The usual method to find promising users involves an untargeted launch followed by observing which users are most enthusiastic and seeking more like them [paulgraham_dttds_chunk_008].
- Ben Silbermann noticed that a lot of the earliest Pinterest users were interested in design [paulgraham_dttds_chunk_008 | paulgraham_dttds_chunk_045].

### Competitive Strategy and Market Entry
- A general rule is to focus on users rather than competitors [paulgraham_htgsi_chunk_112].
- The most important information about competitors is learned via users [paulgraham_htgsi_chunk_112].
- Most successful startups have elements of both strategies (focus on users and competitors) [paulgraham_htgsi_chunk_112].
- Empirical evidence suggests that if colleges want to help their students start startups, the best thing they can do is leave them alone in the right way [paulgraham_htgsi_chunk_112].
- The statement applies specifically to IT startups, with biotech being different [paulgraham_htgsi_chunk_112].

### Domain-Specific Insights
- Inhabitants of non-software domains are less likely to have already solved their problems with software compared to software people [paulgraham_htgsi_chunk_026].
- When entering a new domain, being ignorant can be an advantage because you don't take the status quo for granted [paulgraham_htgsi_chunk_026].
- CS majors aiming to start a startup may benefit more from taking a class on genetics than entrepreneurship [paulgraham_htgsi_chunk_026].
- CS majors aiming to find startup ideas may benefit more from working for a biotech company than a computer hardware or software company [paulgraham_htgsi_chunk_026].
- Microsoft and Facebook both started in January [paulgraham_htgsi_chunk_026].

## LangChain and Multiagent Frameworks

### LangChain Agents
- LangChain’s agent abstraction allows you to build a simple agent in under 10 lines of code [langchainhome_chunk_0039 | langchainpython.langchain.com_chunk_0012].
- LangChain’s agents are built on top of LangGraph [langchainhome_chunk_0039 | langchainpython.langchain.com_chunk_0012 | langchainstudio_chunk_0116 | langchaincontext-engineering_chunk_0100 | langchainguardrails_chunk_0050 | langchainoverview_chunk_0067 | langchainhuman-in-the-loop_chunk_0148 | langchainuse-these-docs_chunk_0022 | langchainagents_chunk_0132 | langchaininstall_chunk_0083 | langchainpython.langchain.com_chunk_0005 | langchainhome_chunk_0032].
- LangGraph provides durable execution, human-in-the-loop support, and persistence [langchainhome_chunk_0039 | langchainpython.langchain.com_chunk_0012].
- LangSmith's visualization tools trace execution paths, capture state transitions, and provide detailed runtime metrics [langchainhome_chunk_0039 | langchainpython.langchain.com_chunk_0012].
- LangSmith's tools trace execution paths, capture state transitions, and provide detailed runtime metrics [langchainhome_chunk_0039].
- LangChain docs can be connected to Claude, VSCode, and more via MCP for real-time answers [langchainhome_chunk_0039 | langchainpython.langchain.com_chunk_0012].

### Deep Agents and LangGraph
- Deep Agents is a "batteries-included" agent with features like automatic context compression, a virtual filesystem, and subagent-spawning [langchainstudio_chunk_0116 | langchaincontext-engineering_chunk_0100 | langchainguardrails_chunk_0050 | langchainoverview_chunk_0067 | langchainhuman-in-the-loop_chunk_0148 | langchainuse-these-docs_chunk_0022 | langchainagents_chunk_0132 | langchaininstall_chunk_0083 | langchainpython.langchain.com_chunk_0005 | langchainhome_chunk_0032].
- LangChain agents can be used directly [langchainstudio_chunk_0116].
- LangGraph is a low-level orchestration framework for advanced needs combining deterministic and agentic workflows [langchainstudio_chunk_0116 | langchaincontext-engineering_chunk_0100 | langchainguardrails_chunk_0050 | langchainoverview_chunk_0067 | langchainhuman-in-the-loop_chunk_0148 | langchainuse-these-docs_chunk_0022 | langchainagents_chunk_0132 | langchaininstall_chunk_0083 | langchainpython.langchain.com_chunk_0005 | langchainhome_chunk_0032].
- LangSmith is used to trace, debug, and evaluate agents built with LangChain, LangGraph, or Deep Agents [langchainstudio_chunk_0116 | langchaincontext-engineering_chunk_0100 | langchainguardrails_chunk_0050 | langchainoverview_chunk_0067 | langchainhuman-in-the-loop_chunk_0148 | langchainuse-these-docs_chunk_0022 | langchainagents_chunk_0132 | langchaininstall_chunk_0083 | langchainpython.langchain.com_chunk_0005 | langchainhome_chunk_0032].

## ⚠ Contradicted Claims
None.

## ❓ Unverified Claims
None.

---
## Source Citation Index

**[langchainagents_chunk_0132]**  
  Source: `langchain_docs`  
  URL: https://python.langchain.com/oss/python/langchain/agents  
  Preview: _**LangChain vs. LangGraph vs. Deep Agents**Start with [Deep Agents](https://python.langchain.com/oss/python/deepagents/overview) for a “batteries-included” agent with features like automatic context c..._

**[langchainagents_chunk_0135]**  
  Source: `langchain_docs`  
  URL: https://python.langchain.com/oss/python/langchain/agents  
  Preview: _result = agent.invoke(     {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]} ) print(result["messages"][-1].content_blocks) ```  See the [Installation instructions](h..._

**[langchaincontext-engineering_chunk_0100]**  
  Source: `langchain_docs`  
  URL: https://python.langchain.com/oss/python/langchain/context-engineering  
  Preview: _**LangChain vs. LangGraph vs. Deep Agents**Start with [Deep Agents](https://python.langchain.com/oss/python/deepagents/overview) for a “batteries-included” agent with features like automatic context c..._

**[langchainguardrails_chunk_0050]**  
  Source: `langchain_docs`  
  URL: https://python.langchain.com/oss/python/langchain/guardrails  
  Preview: _**LangChain vs. LangGraph vs. Deep Agents**Start with [Deep Agents](https://python.langchain.com/oss/python/deepagents/overview) for a “batteries-included” agent with features like automatic context c..._

**[langchainhome_chunk_0032]**  
  Source: `langchain_docs`  
  URL: https://python.langchain.com/langsmith/home  
  Preview: _**LangChain vs. LangGraph vs. Deep Agents**Start with [Deep Agents](/oss/python/deepagents/overview) for a “batteries-included” agent with features like automatic context compression, a virtual filesy..._

**[langchainhome_chunk_0039]**  
  Source: `langchain_docs`  
  URL: https://python.langchain.com/langsmith/home  
  Preview: _## Easy to use, highly flexible agent  LangChain’s agent abstraction is designed to be easy to get started with, letting you build a simple agent in under 10 lines of code. But it also provides enough..._

**[langchainhuman-in-the-loop_chunk_0148]**  
  Source: `langchain_docs`  
  URL: https://python.langchain.com/oss/python/langchain/human-in-the-loop  
  Preview: _**LangChain vs. LangGraph vs. Deep Agents**Start with [Deep Agents](https://python.langchain.com/oss/python/deepagents/overview) for a “batteries-included” agent with features like automatic context c..._

**[langchaininstall_chunk_0083]**  
  Source: `langchain_docs`  
  URL: https://python.langchain.com/oss/python/langchain/install  
  Preview: _**LangChain vs. LangGraph vs. Deep Agents**Start with [Deep Agents](https://python.langchain.com/oss/python/deepagents/overview) for a “batteries-included” agent with features like automatic context c..._

**[langchainoverview_chunk_0067]**  
  Source: `langchain_docs`  
  URL: https://python.langchain.com/oss/python/deepagents/overview  
  Preview: _**LangChain vs. LangGraph vs. Deep Agents**Start with [Deep Agents](https://python.langchain.com/oss/python/deepagents/overview) for a “batteries-included” agent with features like automatic context c..._

**[langchainoverview_chunk_0071]**  
  Source: `langchain_docs`  
  URL: https://python.langchain.com/oss/python/deepagents/overview  
  Preview: _## [​](https://python.langchain.com/oss/python/deepagents/overview#core-benefits)   Core benefits  ## [Standard model interface Different providers have unique APIs for interacting with models, includ..._

**[langchainpython.langchain.com_chunk_0005]**  
  Source: `langchain_docs`  
  URL: https://python.langchain.com/  
  Preview: _**LangChain vs. LangGraph vs. Deep Agents**Start with [Deep Agents](/oss/python/deepagents/overview) for a “batteries-included” agent with features like automatic context compression, a virtual filesy..._

**[langchainpython.langchain.com_chunk_0012]**  
  Source: `langchain_docs`  
  URL: https://python.langchain.com/  
  Preview: _## Easy to use, highly flexible agent  LangChain’s agent abstraction is designed to be easy to get started with, letting you build a simple agent in under 10 lines of code. But it also provides enough..._

**[langchainstudio_chunk_0116]**  
  Source: `langchain_docs`  
  URL: https://python.langchain.com/oss/python/langchain/studio  
  Preview: _**LangChain vs. LangGraph vs. Deep Agents**Start with [Deep Agents](https://python.langchain.com/oss/python/deepagents/overview) for a “batteries-included” agent with features like automatic context c..._

**[langchainuse-these-docs_chunk_0022]**  
  Source: `langchain_docs`  
  URL: https://python.langchain.com/use-these-docs  
  Preview: _**LangChain vs. LangGraph vs. Deep Agents**Start with [Deep Agents](https://python.langchain.com/oss/python/deepagents/overview) for a “batteries-included” agent with features like automatic context c..._

**[paulgraham_dttds_chunk_008]**  
  Source: `do_things_that_dont_scale`  
  URL: data\do_things_that_dont_scale.txt  
  Preview: _en route to the big time as they were taking "professional" photos of their first hosts' apartments.  They were just trying to survive. But in retrospect that too was the optimal path to dominating a ..._

**[paulgraham_dttds_chunk_019]**  
  Source: `do_things_that_dont_scale`  
  URL: data\do_things_that_dont_scale.txt  
  Preview: _friends are not early adopters, you'll no longer have a perfect initial market handed to you on a platter. Among companies, the best early adopters are usually other startups. They're more open to new..._

**[paulgraham_dttds_chunk_022]**  
  Source: `do_things_that_dont_scale`  
  URL: data\do_things_that_dont_scale.txt  
  Preview: _to an extreme, and to pick a single user and act as if they were consultants building something just for that one user.   The initial user serves as the form for your mold; keep tweaking till you fit ..._

**[paulgraham_dttds_chunk_030]**  
  Source: `do_things_that_dont_scale`  
  URL: data\do_things_that_dont_scale.txt  
  Preview: _component will be what it usually is — recruit users manually and give them an overwhelmingly good experience — and the main benefit of treating startups as vectors will be to remind founders they nee..._

**[paulgraham_dttds_chunk_045]**  
  Source: `do_things_that_dont_scale`  
  URL: data\do_things_that_dont_scale.txt  
  Preview: _en route to the big time as they were taking "professional" photos of their first hosts' apartments.  They were just trying to survive. But in retrospect that too was the optimal path to dominating a ..._

**[paulgraham_dttds_chunk_056]**  
  Source: `do_things_that_dont_scale`  
  URL: data\do_things_that_dont_scale.txt  
  Preview: _friends are not early adopters, you'll no longer have a perfect initial market handed to you on a platter. Among companies, the best early adopters are usually other startups. They're more open to new..._

**[paulgraham_dttds_chunk_067]**  
  Source: `do_things_that_dont_scale`  
  URL: data\do_things_that_dont_scale.txt  
  Preview: _component will be what it usually is — recruit users manually and give them an overwhelmingly good experience — and the main benefit of treating startups as vectors will be to remind founders they nee..._

**[paulgraham_htgsi_chunk_026]**  
  Source: `how_to_get_startup_ideas`  
  URL: data\how_to_get_startup_ideas.txt  
  Preview: _another domain: (a) the inhabitants of that domain are not as likely as software people to have already solved their problems with software, and (b) since you come into the new domain totally ignorant..._

**[paulgraham_htgsi_chunk_032]**  
  Source: `how_to_get_startup_ideas`  
  URL: data\how_to_get_startup_ideas.txt  
  Preview: _type of idea too.  The search engines that preceded them shied away from the most radical implications of what they were doing — particularly  that the better a job they did, the faster users would le..._

**[paulgraham_htgsi_chunk_052]**  
  Source: `how_to_get_startup_ideas`  
  URL: data\how_to_get_startup_ideas.txt  
  Preview: _energy required to switch to a new search engine is low.  Which in turn is why search engines are so much better than enterprise software. [ 4 ] This gets harder as you get older.  While the space of ..._

**[paulgraham_htgsi_chunk_054]**  
  Source: `how_to_get_startup_ideas`  
  URL: data\how_to_get_startup_ideas.txt  
  Preview: _you can skip the first phase.  If you're good you'll have no trouble getting hired by these companies when you graduate, regardless of how you spent your summers. [ 9 ] The empirical evidence suggests..._

**[paulgraham_htgsi_chunk_090]**  
  Source: `how_to_get_startup_ideas`  
  URL: data\how_to_get_startup_ideas.txt  
  Preview: _type of idea too.  The search engines that preceded them shied away from the most radical implications of what they were doing — particularly  that the better a job they did, the faster users would le..._

**[paulgraham_htgsi_chunk_110]**  
  Source: `how_to_get_startup_ideas`  
  URL: data\how_to_get_startup_ideas.txt  
  Preview: _energy required to switch to a new search engine is low.  Which in turn is why search engines are so much better than enterprise software. [ 4 ] This gets harder as you get older.  While the space of ..._

**[paulgraham_htgsi_chunk_112]**  
  Source: `how_to_get_startup_ideas`  
  URL: data\how_to_get_startup_ideas.txt  
  Preview: _you can skip the first phase.  If you're good you'll have no trouble getting hired by these companies when you graduate, regardless of how you spent your summers. [ 9 ] The empirical evidence suggests..._

**[paulgraham_kyis_chunk_006]**  
  Source: `keep_your_identity_small`  
  URL: data\keep_your_identity_small.txt  
  Preview: _When that happens, it tends to happen fast, like a core going critical.  The threshold for participating goes down to zero, which brings in more people.  And they tend to say incendiary things, which ..._
