"""Current RMCA-DBN training entry point; original experiment is in Git history."""
if __package__:
    from .evaluation import main
else:
    from evaluation import main

if __name__ == '__main__':
    main()
