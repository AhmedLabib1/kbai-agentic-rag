# KBAI · Agentic RAG

مشروع فريق من 8 أعضاء. المستخدم يرفع ملفات ويسأل عنها. النظام يقرر هل محتاج يسأل المستخدم للتوضيح، يجاوب من المعرفة العامة، أو يبحث في المستندات. في مسار المستندات، بيراجع كفاية الأدلة وبعدين يراجع الإجابة والمراجع قبل عرضها.

**حالة الريبو:** ده starter للشغل المتوازي. الجاهز دلوقتي هو عقود Python، التحقق من شكل الداتا، سجل الأدوات، ملفات بداية لكل Agent، وأمثلة واختبارات من غير إنترنت أو API key. منطق الوكلاء الحقيقي، الموديلات والواجهة والتقييم من مهام الأعضاء. ملفات التحويل الجامعي أمثلة تجريبية. الفريق يختار المجال والموديلات النهائية.

## اختار فرعك

كل الفروع بتبدأ من نفس الـcommit. كل عضو يشتغل على فرعه ويفتح Pull Request إلى `main`. الأدلة التالية موجودة على كل الفروع عشان تقدر تراجع الطرف اللي هيستلم منك.

| العضو | المسؤولية | الفرع ودليل الشغل |
|---|---|---|
| 01 | Supervisor, الدمج والواجهة | [member/01-supervisor-gui](docs/roles/01-supervisor-gui.md) |
| 02 | تحديد مسار السؤال | [member/02-router](docs/roles/02-router.md) |
| 03 | تخطيط البحث وإعادة صياغة السؤال | [member/03-planner-rewriter](docs/roles/03-planner-rewriter.md) |
| 04 | قراءة المستندات والفهرسة والبحث | [member/04-retriever-indexing](docs/roles/04-retriever-indexing.md) |
| 05 | إعادة ترتيب المقاطع | [member/05-reranker](docs/roles/05-reranker.md) |
| 06 | تقييم الأدلة وتحديد الناقص | [member/06-grader](docs/roles/06-grader.md) |
| 07 | كتابة الإجابة وإدارة سجل المحادثة | [member/07-generator-memory](docs/roles/07-generator-memory.md) |
| 08 | مراجعة الإجابة ومقارنة الأنظمة | [member/08-verifier-evaluation](docs/roles/08-verifier-evaluation.md) |

## أول تشغيل

من جذر المشروع، استخدم Python 3.11 أو أحدث. أوامر Windows CMD التالية تختبر العقود وتولّد ملف الشرح للعضو 5 كمثال. استبدل رقم العضو والفرع بدورك. على Linux/macOS استخدم `python3` مكان `py`.

```bat
git switch member/05-reranker
py -m unittest discover -s tests -t . -v
py -m unittest tests.test_member_05 -v
py scripts/handoff.py
```

الأمر الأخير يقرأ الفرع الحالي ويكتب ملفًا مثل `.local/handoff-member-05.md`. ارفع الملف ده لـGPT، أو ارفع ملفات الفرع واذكر رقمك. الملف بيتولّد من نسخة الشغل الحالية وبيشمل الدور والعقود والكود والاختبار الخاصين بيك وأمثلة JSON. لو نزلت الفرع كـZIP من GitHub، استخدم `py scripts/handoff.py 05` وحدد رقمك صراحة. للرفع من أول مرة والمزامنة بعد الـPR، افتح [دليل Git](docs/GIT.md).

## دورة السؤال

1. الـSupervisor يطلب قرار الـRouter. لو محتاج توضيح، يرجّع سؤال توضيحي وينهي الدور. لو السؤال عام، يمر بالـGenerator والـVerifier ويعرض إن الإجابة من المعرفة العامة.
2. لو السؤال عن المستندات، الـSupervisor يشغّل الـPlanner للأسئلة المركبة والـRewriter عند الحاجة. بعد كده يطلب retrieval، ثم reranking، ثم grading.
3. لو الأدلة ناقصة، يعيد البحث في الجزء الناقص ضمن حدود المحاولات. لو كافية، يمرر الأدلة المقبولة للـGenerator.
4. الـVerifier يحدد هل الإجابة جاهزة، تحتاج إعادة صياغة بنفس الأدلة، أو تحتاج بحث جديد. عند الوصول للحدود يعرض النظام السبب المتاح للمستخدم.

## أماكن الشغل

| المكان | هتلاقي فيه إيه؟ |
|---|---|
| [kbai/contracts.py](kbai/contracts.py) و[شرح العقود](docs/CONTRACTS.md) | شكل الـState، مدخلات ومخرجات الوكلاء، والمراجع المشتركة |
| [kbai/services.py](kbai/services.py) | عقود ربط الواجهة بالفهرس والذاكرة والمحادثة والتقييم |
| [kbai/agents](kbai/agents/) | تسعة ملفات Python، واحد لكل Agent |
| [أمثلة](examples/) و[اختبارات](tests/) | مستندات تجريبية، تبادل بيانات كامل، حالات بديلة، واختبارات لكل دور |
| [docs/roles](docs/roles/) | أول مهمة، نطاق الملفات، وشروط قبول الـPR لكل عضو |

## Course delivery checklist

- Python backend with a working desktop or web GUI. Six connected views: document management and counts, chat/history, inspectable sources, actual agent activity, retrieval settings, evaluation and failed cases.
- PDF and TXT ingestion. Store ID, page when available, source text and metadata for overlapping chunks. Persist and reload a local index. Support document removal and rebuild when chunk settings change.
- Implement cosine similarity, TF-IDF or BM25, Top-K and hybrid fusion manually. Handle empty input and zero vectors. Use a pretrained embedder and implement vector storage and agent orchestration within the project.
- All nine agents have independent classes, structured outputs and a shared interface. Validate LLM JSON and tool calls. Apply bounded retries, evidence deduplication, a configurable context budget and session-isolated memory.
- Use at least 20 meaningful documents and 20 test questions. Include answerable, multi-document, follow-up, ambiguous and unanswerable cases. Compare direct LLM, traditional RAG and agentic RAG on the same questions and models where applicable.
- Show correctness against references and a documented rubric, faithfulness/citation validity, latency, agent calls, retrieval rounds and token usage when available. Show retrieval-specific metrics as N/A for direct LLM.
- Raw model clients, pretrained inference, document parsers and GUI libraries are allowed. The assignment excludes LangChain, LangGraph, CrewAI, AutoGen and LlamaIndex. Model training is optional.
