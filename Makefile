.PHONY: help setup health metrics dashboards train ui clean tp6

help:
	@echo "📋 TP6 - Grafana + Prometheus"
	@echo ""
	@echo "Setup:"
	@echo "  make setup      - Start full monitoring stack"
	@echo ""
	@echo "Monitor:"
	@echo "  make health     - Check services health"
	@echo "  make metrics    - Open Prometheus"
	@echo "  make dashboards - Open Grafana"
	@echo "  make ui         - Open all UIs"
	@echo ""
	@echo "Pipeline:"
	@echo "  make train      - Run ML pipeline"
	@echo ""
	@echo "Workflow:"
	@echo "  make tp6        - Complete TP6 workflow"
	@echo "  make clean      - Clean everything"

setup:
	@echo "🚀 Starting TP6 monitoring stack..."
	@echo ""
	docker compose down -v 2>/dev/null || true
	docker compose up -d
	@echo ""
	@echo "⏳ Waiting for services (45s)..."
	@sleep 45
	@echo ""
	@$(MAKE) health

health:
	@echo ""
	@echo "🏥 Services Health:"
	@docker compose ps --format "table {{.Name}}\t{{.Status}}\t{{.Health}}"
	@echo ""

metrics:
	@echo "📊 Opening Prometheus..."
	@xdg-open http://localhost:9090 || open http://localhost:9090 || echo "http://localhost:9090"

dashboards:
	@echo "📈 Opening Grafana..."
	@xdg-open http://localhost:3000 || open http://localhost:3000 || echo "http://localhost:3000"
	@echo ""
	@echo "📍 Grafana Credentials:"
	@echo "   Username: admin"
	@echo "   Password: admin"

train:
	@echo "🎓 Running pipeline..."
	@echo ""
	uv run python -m src.flows.transfer_learning
	@echo ""
	@echo "✅ Pipeline completed!"
	@echo "   Check metrics in Grafana: http://localhost:3000"

ui:
	@echo "📊 Opening all monitoring UIs..."
	@echo ""
	@xdg-open http://localhost:3000 &   # Grafana
	@sleep 1
	@xdg-open http://localhost:9090 &   # Prometheus
	@sleep 1
	@xdg-open http://localhost:8080 &   # cAdvisor
	@sleep 1
	@xdg-open http://localhost:4200 &   # Prefect
	@sleep 1
	@xdg-open http://localhost:5000 &   # MLflow
	@sleep 1
	@xdg-open http://localhost:9001 &   # MinIO
	@echo ""
	@echo "✅ All UIs opened!"

clean:
	@echo "🧹 Cleaning TP6..."
	docker compose down -v
	@echo "✅ Cleaned"

tp6: setup dashboards
	@echo ""
	@echo "================================================================"
	@echo "✅ TP6 Monitoring Stack Ready!"
	@echo "================================================================"
	@echo ""
	@echo "📍 Access Points:"
	@echo "  🎨 Grafana:    http://localhost:3000 (admin/admin)"
	@echo "  📊 Prometheus: http://localhost:9090"
	@echo "  🐳 cAdvisor:   http://localhost:8080"
	@echo "  🔄 Prefect:    http://localhost:4200"
	@echo "  📈 MLflow:     http://localhost:5000"
	@echo "  💾 MinIO:      http://localhost:9001"
	@echo ""
	@echo "🎯 Next Steps:"
	@echo "  1. Open Grafana and explore the dashboard"
	@echo "  2. Run: make train"
	@echo "  3. Watch metrics update in real-time!"
	@echo "================================================================"
train-demo:
	@echo "🔥 Training demo (30s)..."
	uv run python -m src.flows.training_pipeline

tp7: setup train-demo
	@echo ""
	@echo "✅ TP7 Complete!"
	@echo "   Check MLflow for training metrics"