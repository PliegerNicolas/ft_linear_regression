#* *************************************************************************** *#
#* *                                    ID                                   * *#
#* *************************************************************************** *#

# Program name
NAME				:= ft_linear_regression

# Entry points (cf. pyproject.toml => [project.scripts])
TRAIN				:= train
PREDICT				:= predict

#* *************************************************************************** *#
#* *                               ENVIRONMENT                               * *#
#* *************************************************************************** *#

# Execut...
PYTHON				?= python3

# Virtual environment
VENV_DIR			:= .venv
VENV_BIN			:= $(VENV_DIR)/bin
VENV_BUILD_STAMP	:= $(VENV_DIR)/.installed

# Data
DATA_DIR			:= data

#* *************************************************************************** *#
#* *                               DEPENDENCIES                              * *#
#* *************************************************************************** *#

include mk/ansi-codes.mk
include mk/messages.mk

# #* *************************************************************************** *#
# #* *                                  RULES                                  * *#
# #* *************************************************************************** *#

.DEFAULT_GOAL := all

.PHONY: all
all: install

.PHONY: install
install: $(VENV_BUILD_STAMP)


$(VENV_BUILD_STAMP): pyproject.toml
	@$(call messages.venv.create,$(VENV_DIR))
	@$(PYTHON) -m venv $(VENV_DIR)
	@$(call messages.venv.setup,$(NAME),$(VENV_DIR))
	@$(VENV_BIN)/pip install --quiet --upgrade pip
	@$(VENV_BIN)/pip install --quiet --editable .
	@touch $@
	@$(call messages.venv.success,$(NAME))

.PHONY: clean
clean:
	@$(call messages.clean,$(DATA_DIR))
	@rm -rf $(DATA_DIR)/*

.PHONY: fclean
fclean:
	@$(call messages.clean,$(DATA_DIR))
	@rm -rf $(DATA_DIR)/*
	@$(call messages.fclean,$(VENV_DIR))
	@rm -rf $(VENV_DIR)

.PHONY: re
re:
	@$(MAKE) --no-print-directory all
