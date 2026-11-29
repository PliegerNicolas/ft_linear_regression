#* *************************************************************************** *#
#* *                                    ID                                   * *#
#* *************************************************************************** *#

# Program name
NAME					:= ft_linear_regression

# Entry points (cf. pyproject.toml => [project.scripts])
TRAIN					:= train
PREDICT					:= predict

#* *************************************************************************** *#
#* *                               ENVIRONMENT                               * *#
#* *************************************************************************** *#

# Executables
PYTHON					?= python3

# Sources
SOURCES_DIR				:= srcs

# Data
DATA_DIR				:= data
DATA_SOURCES			:= $(DATA_DIR)/sources
DATA_GENERATED			:= $(DATA_DIR)/generated

# Virtual environment
VENV_DIR				:= .venv
VENV_BIN				:= $(VENV_DIR)/bin
VENV_BUILD_STAMP		:= $(VENV_DIR)/.installed
VENV_BUILD_DEV_STAMP	:= $(VENV_DIR)/.installed-dev

#* *************************************************************************** *#
#* *                               DEPENDENCIES                              * *#
#* *************************************************************************** *#

include mk/ansi-codes.mk
include mk/messages.mk

#* *************************************************************************** *#
#* *                                  RULES                                  * *#
#* *************************************************************************** *#

.DEFAULT_GOAL := all

.PHONY: all
all: install

.PHONY: install
install: $(VENV_BUILD_STAMP)

.PHONY: install-dev
install-dev: $(VENV_BUILD_DEV_STAMP)

$(VENV_BUILD_STAMP): pyproject.toml
	@$(call messages.venv.create,$(VENV_DIR))
	@$(PYTHON) -m venv $(VENV_DIR)
	@$(call messages.venv.setup,$(NAME),$(VENV_DIR))
	@$(VENV_BIN)/pip install --quiet --upgrade pip
	@$(VENV_BIN)/pip install --quiet --editable .
	@touch $@
	@$(call messages.venv.success,$(NAME))

$(VENV_BUILD_DEV_STAMP): $(VENV_BUILD_STAMP)
	@$(call messages.venv.setup,$(NAME) [dev],$(VENV_DIR))
	@$(VENV_BIN)/pip install --quiet --editable ".[dev]"
	@touch $@
	@$(call messages.venv.success,$(NAME) [dev])

.PHONY: lint
lint: install-dev
	@$(VENV_BIN)/flake8 $(SOURCES_DIR)
	@$(VENV_BIN)/mypy $(SOURCES_DIR)

.PHONY: clean
clean:
	@$(call messages.clean,$(DATA_GENERATED))
	@rm -rf $(DATA_GENERATED)/*

.PHONY: fclean
fclean: clean
	@$(call messages.fclean,$(VENV_DIR))
	@rm -rf $(VENV_DIR)
	@find $(SOURCES_DIR) -type d -name __pycache__ -prune -exec rm -rf {} +
	@rm -rf .mypy_cache

.PHONY: re
re: fclean
	@$(MAKE) --no-print-directory all
